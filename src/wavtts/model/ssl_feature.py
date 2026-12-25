from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn
from transformers import AutoFeatureExtractor, AutoModel

from wavtts.model.utils import lens_to_mask


class SSLFeatureExtractor(nn.Module):
    """Frozen SSL audio feature extractor for online REPA targets.

    Generic over HuggingFace SSL encoders such as HuBERT, Wav2Vec2, and WavLM.
    Returns padded hidden states and estimated hidden-state lengths for a padded waveform batch.
    """

    def __init__(
        self,
        model_path: str,
        layer_index: int = -1,
        source_sample_rate: int = 16000,
        target_sample_rate: int | None = None,
        trust_remote_code: bool = False,
        normalize: bool = False,
        freeze: bool = True,
        use_attention_mask: bool = True,
    ):
        super().__init__()
        self.model_path = model_path
        self.layer_index = layer_index
        self.source_sample_rate = int(source_sample_rate)
        self.normalize = normalize
        self.use_attention_mask = use_attention_mask

        print(f"Loading SSL feature extractor from: {model_path}")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        self.ssl_model = AutoModel.from_pretrained(model_path, trust_remote_code=trust_remote_code)

        inferred_sample_rate = getattr(self.feature_extractor, "sampling_rate", None)
        if target_sample_rate is None:
            if inferred_sample_rate is None:
                raise ValueError(
                    "target_sample_rate is required because the SSL feature extractor "
                    "does not expose `sampling_rate`."
                )
            target_sample_rate = inferred_sample_rate
        self.target_sample_rate = int(target_sample_rate)

        if freeze:
            self.ssl_model.eval()
            for param in self.ssl_model.parameters():
                param.requires_grad = False

        if self.source_sample_rate != self.target_sample_rate:
            self.resampler = torchaudio.transforms.Resample(
                orig_freq=self.source_sample_rate,
                new_freq=self.target_sample_rate,
            )
        else:
            self.resampler = None

        self._model_accepts_attention_mask = self._accepts_kwarg(self.ssl_model.forward, "attention_mask")

    @staticmethod
    def _accepts_kwarg(fn, name: str) -> bool:
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return True
        return name in signature.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
        )

    def _resampled_lengths(self, wav_lengths: torch.Tensor) -> torch.Tensor:
        wav_lengths = wav_lengths.to(dtype=torch.long)
        if self.source_sample_rate == self.target_sample_rate:
            return wav_lengths
        return torch.ceil(wav_lengths.float() * self.target_sample_rate / self.source_sample_rate).long()

    def _feature_lengths(self, input_lengths: torch.Tensor, feature_time: int) -> torch.Tensor:
        model = self.ssl_model
        if hasattr(model, "_get_feat_extract_output_lengths"):
            lengths = model._get_feat_extract_output_lengths(input_lengths.to(device=next(model.parameters()).device))
            return lengths.to(dtype=torch.long)

        max_input_len = int(input_lengths.max().item()) if input_lengths.numel() > 0 else 0
        if max_input_len <= 0:
            return torch.zeros_like(input_lengths, dtype=torch.long)
        lengths = torch.ceil(input_lengths.float() / max_input_len * feature_time).long()
        return lengths.clamp(min=1, max=feature_time)

    def _select_hidden_state(self, outputs):
        if self.layer_index == -1:
            return outputs.last_hidden_state
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            raise ValueError(
                f"SSL model did not return hidden_states, cannot use layer_index={self.layer_index}."
            )
        if not (0 <= self.layer_index < len(hidden_states)):
            raise ValueError(
                f"Invalid SSL layer_index={self.layer_index}; available range is 0..{len(hidden_states) - 1}."
            )
        return hidden_states[self.layer_index]

    def _ensure_device(self, device: torch.device):
        model_device = next(self.ssl_model.parameters()).device
        if model_device != device:
            self.ssl_model.to(device)
        if self.resampler is not None:
            self.resampler.to(device)
        self.ssl_model.eval()

    @torch.no_grad()
    def forward(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract SSL features.

        Args:
            wav: Padded waveform tensor with shape [B, T] or [B, 1, T].
            wav_lengths: Valid waveform lengths before padding, in source sample-rate samples.

        Returns:
            features: [B, T_ssl, D]
            feature_lengths: [B]
        """
        if wav.ndim == 3:
            if wav.shape[1] != 1:
                wav = wav.mean(dim=1)
            else:
                wav = wav.squeeze(1)
        if wav.ndim != 2:
            raise ValueError(f"Expected wav shape [B, T] or [B, 1, T], got {tuple(wav.shape)}")

        device = wav.device
        batch, max_wav_len = wav.shape
        if wav_lengths is None:
            wav_lengths = torch.full((batch,), max_wav_len, device=device, dtype=torch.long)
        else:
            wav_lengths = wav_lengths.to(device=device, dtype=torch.long)

        self._ensure_device(device)

        if self.resampler is not None:
            wav = self.resampler(wav.float())
        else:
            wav = wav.float()
        input_lengths = self._resampled_lengths(wav_lengths).to(device=device)
        input_lengths = input_lengths.clamp(min=1, max=wav.shape[-1])

        wav_cpu = wav.detach().cpu()
        input_lengths_cpu = input_lengths.detach().cpu()
        audio_list = [wav_cpu[i, : int(input_lengths_cpu[i].item())].numpy() for i in range(batch)]
        encoded = self.feature_extractor(
            audio_list,
            sampling_rate=self.target_sample_rate,
            padding=True,
            return_attention_mask=self.use_attention_mask,
            return_tensors="pt",
        )

        model_device = next(self.ssl_model.parameters()).device
        input_values = encoded.input_values.to(device=model_device)
        model_kwargs = {"input_values": input_values, "output_hidden_states": True}
        if (
            self.use_attention_mask
            and self._model_accepts_attention_mask
            and hasattr(encoded, "attention_mask")
            and encoded.attention_mask is not None
        ):
            model_kwargs["attention_mask"] = encoded.attention_mask.to(device=model_device)

        outputs = self.ssl_model(**model_kwargs)
        features = self._select_hidden_state(outputs)
        if self.normalize:
            features = F.normalize(features, dim=-1)

        feature_lengths = self._feature_lengths(input_lengths.to(device=model_device), features.shape[1])
        feature_lengths = feature_lengths.clamp(min=1, max=features.shape[1]).to(device=device)
        max_feature_len = int(feature_lengths.max().item()) if feature_lengths.numel() > 0 else features.shape[1]
        features = features[:, :max_feature_len, :]
        feature_mask = lens_to_mask(feature_lengths, length=features.shape[1]).to(device=features.device)
        features = features.masked_fill(~feature_mask.unsqueeze(-1), 0.0)

        return features.to(device=device), feature_lengths

import inspect
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

import wavtts.model.cfm as cfm_module
from wavtts.eval import eval_infer_batch
from wavtts.infer import utils_infer
from wavtts.model import CFM, DiT


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "src" / "wavtts" / "configs"


def make_tiny_cfm(
    mask_prompt_noisy_latent: bool = False,
    speech_align_depth: int = -1,
    z_dim: tuple[int, ...] = (12,),
    use_repa_ssl_feature_loss: bool = False,
    repa_ssl_feature_loss_weight: float = 0.0,
) -> CFM:
    torch.manual_seed(0)
    dit = DiT(
        dim=32,
        depth=2,
        heads=2,
        dim_head=16,
        ff_mult=2,
        wav_frame_len=16,
        text_num_embeds=32,
        text_dim=16,
        conv_layers=0,
        use_audio_proj=False,
        speech_align_depth=speech_align_depth,
        z_dim=list(z_dim),
        align_mlp_dim=24,
    )
    with torch.no_grad():
        dit.proj_out.weight.normal_(0.0, 0.05)
        dit.proj_out.bias.normal_(0.0, 0.05)

    return CFM(
        transformer=dit,
        waveform_kwargs={"wav_frame_len": 16, "target_sample_rate": 16000},
        prediction="x_pred",
        loss_space="v",
        t_sampling="logistic_normal",
        P_mean=-0.8,
        P_std=0.8,
        t_eps=0.02,
        latents_scale=9.0,
        mask_prompt_noisy_latent=mask_prompt_noisy_latent,
        use_repa_ssl_feature_loss=use_repa_ssl_feature_loss,
        repa_ssl_feature_loss_weight=repa_ssl_feature_loss_weight,
        repa_ssl_feature_source="online",
        repa_ssl_model_path="mock/wavlm",
        repa_ssl_loss_mask="target",
        use_aux_mel_loss=False,
        joint_cond_drop_prob=0.0,
        audio_drop_prob=0.0,
        cond_drop_prob=0.0,
    )


class FakeSSLFeatureExtractor:
    def __init__(self, **_kwargs):
        self.calls = 0

    def __call__(self, wav, wav_lengths):
        self.calls += 1
        batch = wav.shape[0]
        feat_lens = (wav_lengths // 16).clamp(min=1)
        max_len = int(feat_lens.max().item())
        feats = torch.randn(batch, max_len, 12, device=wav.device, dtype=torch.float32)
        return feats, feat_lens


class TestWavTTSv1NPMAndREPA(unittest.TestCase):
    def test_configs_default_and_v1(self):
        cfg_default = OmegaConf.load(CONFIG_DIR / "WavTTS.yaml")
        cfg_v1 = OmegaConf.load(CONFIG_DIR / "WavTTS_v1.yaml")

        self.assertFalse(bool(cfg_default.model.cfm.get("mask_prompt_noisy_latent", False)))
        self.assertFalse(bool(cfg_default.model.cfm.get("use_repa_ssl_feature_loss", False)))
        self.assertNotIn("speech_align_depth", cfg_default.model.arch)

        self.assertTrue(bool(cfg_v1.model.cfm.get("mask_prompt_noisy_latent", False)))
        self.assertTrue(bool(cfg_v1.model.cfm.get("use_repa_ssl_feature_loss", False)))
        self.assertEqual(cfg_v1.model.cfm.repa_ssl_feature_loss_weight, 0.1)
        self.assertEqual(cfg_v1.model.cfm.repa_ssl_feature_source, "online")
        self.assertEqual(cfg_v1.model.cfm.repa_ssl_model_path, "microsoft/wavlm-base-plus")
        self.assertEqual(cfg_v1.model.arch.speech_align_depth, 16)
        self.assertEqual(list(cfg_v1.model.arch.z_dim), [768])

    def test_forward_masks_only_prompt_positions_when_enabled(self):
        model_off = make_tiny_cfm(mask_prompt_noisy_latent=False)
        model_on = make_tiny_cfm(mask_prompt_noisy_latent=True)
        model_on.load_state_dict(model_off.state_dict())

        inp = torch.randn(2, 64)
        text = torch.randint(0, 16, (2, 8))
        lens = torch.tensor([64, 48], dtype=torch.long)

        fixed_span = torch.zeros(2, 64, dtype=torch.bool)
        fixed_span[0, 16:64] = True
        fixed_span[1, 16:48] = True

        recorded_off = []
        recorded_on = []

        def hook_off(_mod, _args, kwargs):
            recorded_off.append((kwargs["x"].detach().clone(), kwargs["cond"].detach().clone()))

        def hook_on(_mod, _args, kwargs):
            recorded_on.append((kwargs["x"].detach().clone(), kwargs["cond"].detach().clone()))

        h1 = model_off.transformer.register_forward_pre_hook(hook_off, with_kwargs=True)
        h2 = model_on.transformer.register_forward_pre_hook(hook_on, with_kwargs=True)
        try:
            with patch.object(cfm_module, "mask_from_frac_lengths", return_value=fixed_span.clone()):
                torch.manual_seed(123)
                loss_off, *_ = model_off(inp, text, lens=lens)
            with patch.object(cfm_module, "mask_from_frac_lengths", return_value=fixed_span.clone()):
                torch.manual_seed(123)
                loss_on, *_ = model_on(inp, text, lens=lens)
        finally:
            h1.remove()
            h2.remove()

        x_off, cond_off = recorded_off[0]
        x_on, cond_on = recorded_on[0]

        self.assertTrue(torch.equal(cond_off, cond_on))

        valid_mask = torch.zeros(2, 64, dtype=torch.bool)
        valid_mask[0, :64] = True
        valid_mask[1, :48] = True
        prompt_mask = valid_mask & ~fixed_span

        self.assertTrue(torch.all(x_on[prompt_mask] == 0.0))
        self.assertFalse(torch.all(x_off[prompt_mask] == 0.0))
        self.assertTrue(torch.equal(x_on[fixed_span], x_off[fixed_span]))
        self.assertFalse(torch.equal(loss_off, loss_on))

    def test_sample_masks_prompt_on_every_ode_step_and_preserves_prompt_output(self):
        model_off = make_tiny_cfm(mask_prompt_noisy_latent=False)
        model_on = make_tiny_cfm(mask_prompt_noisy_latent=True)
        model_on.load_state_dict(model_off.state_dict())

        cond = torch.randn(1, 32)
        text = torch.randint(0, 16, (1, 6))
        duration = 64

        seen_off = []
        seen_on = []

        def hook_off(_mod, _args, kwargs):
            seen_off.append(kwargs["x"].detach().clone())

        def hook_on(_mod, _args, kwargs):
            seen_on.append(kwargs["x"].detach().clone())

        h1 = model_off.transformer.register_forward_pre_hook(hook_off, with_kwargs=True)
        h2 = model_on.transformer.register_forward_pre_hook(hook_on, with_kwargs=True)
        try:
            out_off, _ = model_off.sample(
                cond=cond,
                text=text,
                duration=duration,
                steps=4,
                cfg_strength=2.0,
                timestep_mapping="power",
                timestep_power=2.0,
                shift=3.0,
                seed=7,
            )
            out_on, _ = model_on.sample(
                cond=cond,
                text=text,
                duration=duration,
                steps=4,
                cfg_strength=2.0,
                timestep_mapping="power",
                timestep_power=2.0,
                shift=3.0,
                seed=7,
            )
        finally:
            h1.remove()
            h2.remove()

        self.assertEqual(len(seen_on), 4)
        self.assertEqual(len(seen_off), 4)
        for step_x in seen_on:
            self.assertTrue(torch.all(step_x[:, :32] == 0.0))
            self.assertFalse(torch.all(step_x[:, 32:] == 0.0))
        for step_x in seen_off:
            self.assertFalse(torch.all(step_x[:, :32] == 0.0))

        self.assertTrue(torch.allclose(out_on[:, :32], cond, atol=1e-5))
        self.assertTrue(torch.allclose(out_off[:, :32], cond, atol=1e-5))
        self.assertFalse(torch.allclose(out_on[:, 32:], out_off[:, 32:]))

    def test_sample_no_ref_audio_does_not_mask(self):
        model_on = make_tiny_cfm(mask_prompt_noisy_latent=True)
        cond = torch.randn(1, 32)
        text = torch.randint(0, 16, (1, 6))
        seen = []

        def hook(_mod, _args, kwargs):
            seen.append(kwargs["x"].detach().clone())

        h = model_on.transformer.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            model_on.sample(
                cond=cond,
                text=text,
                duration=64,
                steps=2,
                cfg_strength=0.0,
                timestep_mapping="uniform",
                no_ref_audio=True,
                seed=7,
            )
        finally:
            h.remove()

        self.assertEqual(len(seen), 2)
        self.assertFalse(torch.all(seen[0][:, :32] == 0.0))

    def test_online_repa_lazy_during_inference_and_active_during_training(self):
        model = make_tiny_cfm(
            mask_prompt_noisy_latent=True,
            speech_align_depth=1,
            z_dim=(12,),
            use_repa_ssl_feature_loss=True,
            repa_ssl_feature_loss_weight=0.1,
        )

        # Inference must never instantiate SSLFeatureExtractor or register it in state_dict
        self.assertIsNone(model.repa_ssl_extractor)
        with patch.object(cfm_module, "SSLFeatureExtractor", side_effect=AssertionError("Must not load SSL in sample")):
            out, _ = model.sample(
                cond=torch.randn(1, 32),
                text=torch.randint(0, 16, (1, 6)),
                duration=64,
                steps=2,
                cfg_strength=2.0,
                timestep_mapping="power",
                timestep_power=2.0,
                shift=3.0,
                seed=7,
            )
        self.assertEqual(tuple(out.shape), (1, 64))
        self.assertIsNone(model.repa_ssl_extractor)

        # Training lazily initializes extractor, computes non-zero REPA loss, and does not register SSL params
        model.train()
        inp = torch.randn(2, 64)
        text = torch.randint(0, 16, (2, 8))
        lens = torch.tensor([64, 48], dtype=torch.long)

        with patch.object(cfm_module, "SSLFeatureExtractor", FakeSSLFeatureExtractor):
            loss, _, _, loss_dict = model(inp, text, lens=lens)
            loss.backward()

        self.assertIsInstance(model.repa_ssl_extractor, FakeSSLFeatureExtractor)
        self.assertEqual(model.repa_ssl_extractor.calls, 1)
        self.assertGreater(loss_dict["repa_ssl_feature_loss"].item(), 0.0)
        self.assertFalse(any("repa_ssl_extractor" in k for k in model.state_dict()))
        # SpeechAlignMLP received gradients
        align_grads = [p.grad for p in model.transformer.speech_align_layers.parameters()]
        self.assertTrue(all(g is not None and torch.any(g != 0) for g in align_grads))

    def test_infer_cli_default_and_v1_routing(self):
        cases = [
            ([], "WavTTS_Large", False, "hf://worstchan/WavTTS/model_1200000.pt"),
            (["--model", "WavTTS"], "WavTTS_Large", False, "hf://worstchan/WavTTS/model_1200000.pt"),
            (["--model", "WavTTS_v1"], "WavTTS_v1_Large", True, "hf://worstchan/WavTTS/WavTTS_v1.pt"),
            (
                ["--model_cfg", str(CONFIG_DIR / "WavTTS_v1.yaml")],
                "WavTTS_v1_Large",
                True,
                "hf://worstchan/WavTTS/WavTTS_v1.pt",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            config = Path(tmpdir) / "basic.toml"
            config.write_text('model = "WavTTS"\nckpt_file = ""\n', encoding="utf-8")

            for extra_argv, expected_name, expected_npm, expected_uri in cases:
                with self.subTest(argv=extra_argv):
                    resolved = {}

                    class StopBeforeLoad(Exception):
                        pass

                    def fake_cached_path(uri):
                        resolved["uri"] = uri
                        return f"/cached/{Path(uri).name}"

                    def fake_load_model(*_args, **kwargs):
                        frame = inspect.currentframe().f_back
                        resolved["model_name"] = frame.f_locals["model_cfg"].model.name
                        resolved["cfm_kwargs"] = dict(kwargs["cfm_kwargs"])
                        raise StopBeforeLoad

                    argv = ["wavtts_infer-cli", "-c", str(config), *extra_argv]
                    with (
                        patch.object(sys, "argv", argv),
                        patch("cached_path.cached_path", new=fake_cached_path),
                        patch.object(utils_infer, "load_model", new=fake_load_model),
                    ):
                        with self.assertRaises(StopBeforeLoad):
                            runpy.run_module("wavtts.infer.infer_cli", run_name="__main__")

                    self.assertEqual(resolved["model_name"], expected_name)
                    self.assertEqual(bool(resolved["cfm_kwargs"].get("mask_prompt_noisy_latent", False)), expected_npm)
                    self.assertEqual(resolved["uri"], expected_uri)

    def test_eval_infer_batch_default_ckpt_mapping(self):
        self.assertEqual(eval_infer_batch.DEFAULT_MODEL, "WavTTS")
        self.assertEqual(
            eval_infer_batch.DEFAULT_CKPT_FILES["WavTTS"],
            "hf://worstchan/WavTTS/model_1200000.pt",
        )
        self.assertEqual(
            eval_infer_batch.DEFAULT_CKPT_FILES["WavTTS_v1"],
            "hf://worstchan/WavTTS/WavTTS_v1.pt",
        )


if __name__ == "__main__":
    unittest.main()

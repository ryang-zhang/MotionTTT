"""CPU tests for the Cosmos action-only TTT fast paths."""

from __future__ import annotations

from collections import OrderedDict
from types import MethodType, SimpleNamespace

import pytest
import torch

from DiT4DiT.model.modules.vlm.Cosmos25 import (
    Cosmos25FeatureExtractor,
    _Cosmos25_Interface,
    _EarlyExitAfterExtract,
)


def _bare_extractor() -> Cosmos25FeatureExtractor:
    extractor = Cosmos25FeatureExtractor.__new__(Cosmos25FeatureExtractor)
    torch.nn.Module.__init__(extractor)
    extractor._hook_handle = None
    return extractor


def test_projected_prompt_embeddings_are_deduplicated_and_cached():
    extractor = _bare_extractor()
    extractor.max_sequence_length = 4
    extractor.projected_prompt_cache_size = 2
    extractor._projected_prompt_cache = OrderedDict()

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.crossattn_proj = torch.nn.Linear(3, 2, bias=False)
            with torch.no_grad():
                self.crossattn_proj.weight.copy_(
                    torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                )

    extractor.transformer = Transformer()
    encode_calls = []

    def encode_prompt(self, prompt, **kwargs):
        del kwargs
        value = 1.0 if prompt[0] == "alpha" else 2.0
        encode_calls.append(prompt[0])
        return torch.full((1, 4, 3), value), None

    extractor.encode_prompt = MethodType(encode_prompt, extractor)
    batch = extractor._get_projected_prompt_embeds(
        ["alpha", "alpha", "beta"],
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert batch.shape == (3, 4, 2)
    assert encode_calls == ["alpha", "beta"]
    assert torch.equal(batch[0], batch[1])

    extractor._get_projected_prompt_embeds(
        ["alpha"], device=torch.device("cpu"), dtype=torch.float32
    )
    assert encode_calls == ["alpha", "beta"]


def test_extract_layer_hook_stops_later_cosmos_blocks():
    extractor = _bare_extractor()

    class AddBlock(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.calls = 0

        def forward(self, hidden):
            self.calls += 1
            return hidden + self.value

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList(
                [AddBlock(1.0), AddBlock(2.0), AddBlock(4.0)]
            )

        def forward(self, hidden):
            for block in self.transformer_blocks:
                hidden = block(hidden)
            return hidden

    extractor.transformer = Transformer()
    extractor.extract_layer = 1
    extractor._hook_handle = None
    extractor._cached_hidden = []
    extractor._capture_hidden_enabled = True
    extractor._early_exit_armed = True
    extractor._register_hook()

    with pytest.raises(_EarlyExitAfterExtract) as exc_info:
        extractor.transformer(torch.zeros(1))

    assert torch.equal(exc_info.value.hidden, torch.tensor([3.0]))
    assert [block.calls for block in extractor.transformer.transformer_blocks] == [
        1,
        1,
        0,
    ]


def test_action_only_inputs_do_not_touch_future_frames():
    interface = _Cosmos25_Interface.__new__(_Cosmos25_Interface)
    torch.nn.Module.__init__(interface)
    interface.compute_future_video_loss = False

    current = torch.zeros(3, 16, 16)
    inputs = interface.build_cosmos_inputs(
        images=[[current, object()]], instructions=["move"]
    )
    assert inputs["videos"].shape == (1, 1, 3, 16, 16)
    assert inputs["future_videos"] is None


@pytest.mark.parametrize("load_text_encoder", [False, True])
def test_pipeline_construction_skips_text_components_only_when_requested(monkeypatch, load_text_encoder):
    from diffusers import Cosmos2_5_PredictBasePipeline

    def load_pipeline(*args, **kwargs):
        if not load_text_encoder:
            assert kwargs["text_encoder"] is None
            assert kwargs["tokenizer"] is None
        else:
            assert "text_encoder" not in kwargs and "tokenizer" not in kwargs
        transformer = torch.nn.Module()
        transformer.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(1, 1)])
        return SimpleNamespace(
            transformer=transformer, vae=torch.nn.Linear(1, 1),
            scheduler=object(), video_processor=object(),
            text_encoder=torch.nn.Linear(1, 1) if load_text_encoder else None,
            tokenizer=object() if load_text_encoder else None,
        )

    monkeypatch.setattr(Cosmos2_5_PredictBasePipeline, "from_pretrained", load_pipeline)
    extractor = Cosmos25FeatureExtractor("tiny-model", load_text_encoder=load_text_encoder)
    assert hasattr(extractor, "text_encoder") == load_text_encoder
    assert hasattr(extractor, "tokenizer") == load_text_encoder
    assert any(k.startswith("text_encoder.") for k in extractor.state_dict()) == load_text_encoder


def test_skipping_text_encoder_requires_an_offline_cache():
    config = SimpleNamespace(framework=SimpleNamespace(cosmos25={
        "base_model": "tiny-model", "load_text_encoder": False,
    }))
    with pytest.raises(ValueError, match="requires a prompt_embeds_path cache"):
        _Cosmos25_Interface(config)


def _forward_test_extractor(*, early_exit=False, device="cpu"):
    """Exercise the actual extractor forward using tiny CPU or CUDA components."""
    extractor = _bare_extractor()
    modes = {"text": [], "vae": [], "transformer": []}

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, value):
            return value * self.weight

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([Scale()])
            self.crossattn_proj = torch.nn.Linear(1, 1)
            self.config = SimpleNamespace(in_channels=2)
            self.dtype = torch.float32

        def forward(self, hidden_states, encoder_hidden_states, **kwargs):
            modes["transformer"].append(torch.is_grad_enabled())
            text = self.crossattn_proj(encoder_hidden_states).mean()
            return (self.transformer_blocks[0](hidden_states) + text,)

    extractor.transformer = Transformer().to(device)
    extractor.vae = Scale().to(device)
    extractor.vae.dtype = torch.float32
    extractor.scheduler = SimpleNamespace(
        set_timesteps=lambda count, device: None,
        timesteps=torch.tensor([1.0]), sigmas=torch.tensor([0.5]),
        config=SimpleNamespace(prediction_type="flow_prediction"),
    )
    extractor.config = SimpleNamespace(framework=SimpleNamespace(cosmos25=SimpleNamespace(
        future_loss_type="flow_matching",
        flow_matching=SimpleNamespace(time_distribution="uniform", high_sigma_ratio=None),
    )))
    extractor.max_sequence_length = 4
    extractor.cache_projected_prompt_embeds = False
    extractor.early_exit_after_extract = early_exit
    extractor.vae_scale_factor_temporal = 1
    extractor.extract_layer = 0
    extractor._cached_hidden = []
    extractor._register_hook()

    def encode_prompt(self, **kwargs):
        modes["text"].append(torch.is_grad_enabled())
        return torch.ones(1, 4, 1, device=self.device), None

    def coerce_video(self, videos, **kwargs):
        return videos

    def prepare_latents(self, video, **kwargs):
        modes["vae"].append(torch.is_grad_enabled())
        latents = torch.ones(1, 1, 2, 1, 1, device=self.device)
        conditional = self.vae(latents) + video.mean()
        mask = torch.zeros_like(latents)
        mask[:, :, 0] = 1
        return latents, conditional, mask, mask

    def encode_video(self, video):
        assert not torch.is_grad_enabled()
        assert video.device == self.device
        return torch.zeros(1, 1, 2, 1, 1, device=self.device)

    extractor.encode_prompt = MethodType(encode_prompt, extractor)
    extractor._coerce_videos_to_bcthw = MethodType(coerce_video, extractor)
    extractor.prepare_latents = MethodType(prepare_latents, extractor)
    extractor._encode_video_to_latents_norm = MethodType(encode_video, extractor)
    return extractor, modes


@pytest.mark.parametrize("early_exit", [False, True])
def test_detached_forward_disables_grad_but_action_head_can_backpropagate(early_exit):
    extractor, modes = _forward_test_extractor(early_exit=early_exit)
    videos = torch.ones(1, 3, 1, 16, 16, requires_grad=True)
    hidden = extractor(prompts=["move"], videos=videos, height=16, width=16, num_frames_out=2)
    assert all(values == [False] for values in modes.values())
    assert not hidden.requires_grad and not hidden.is_inference()
    assert torch.is_grad_enabled()  # The action branch keeps its outer gradient context.

    action_head = torch.nn.Linear(2, 1)
    action_head(hidden.reshape(1, 2)).sum().backward()
    assert action_head.weight.grad is not None
    assert videos.grad is None
    assert all(p.grad is None for p in extractor.parameters())

    reference = extractor(
        prompts=["move"], videos=videos, height=16, width=16,
        num_frames_out=2, detach=False,
    )
    torch.testing.assert_close(hidden, reference)


@pytest.mark.parametrize("outer_grad_enabled", [False, True])
def test_future_video_supervision_keeps_gradients_and_respects_outer_context(outer_grad_enabled):
    extractor, modes = _forward_test_extractor()
    with torch.set_grad_enabled(outer_grad_enabled):
        hidden, _, loss = extractor(
            prompts=["move"], videos=torch.ones(1, 3, 1, 16, 16),
            height=16, width=16, num_frames_out=2,
            gt_future_videos=torch.zeros(1, 1, 3, 16, 16),
        )
    assert modes["transformer"] == [False, outer_grad_enabled]
    assert loss.requires_grad == outer_grad_enabled
    assert not hidden.requires_grad
    if outer_grad_enabled:
        loss.backward()
        assert extractor.transformer.transformer_blocks[0].weight.grad is not None
        assert extractor.transformer.crossattn_proj.weight.grad is not None


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_no_grad_features_do_not_poison_amp_weight_cache_for_video_backward(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    extractor = _bare_extractor()
    extractor.early_exit_after_extract = False
    extractor.feature_forward_no_grad = True

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 4)

        def forward(self, hidden_states):
            return self.projection(hidden_states)

    extractor.transformer = Transformer().to(device_type)
    inputs = torch.ones(2, 4, device=device_type)
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        features = extractor._feature_transformer_forward(
            detach=True, need_generate=False, hidden_states=inputs,
        )
        assert not features.requires_grad
        video_pred = extractor.transformer(hidden_states=inputs)
        video_loss = video_pred.float().square().mean()
    assert video_loss.requires_grad
    video_loss.backward()
    assert extractor.transformer.projection.weight.grad is not None


def test_full_finetuning_config_enables_video_and_action_training():
    from omegaconf import OmegaConf
    from DiT4DiT.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups

    cfg = OmegaConf.load("DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_full.yaml")
    assert cfg.framework.cosmos25.compute_future_video_loss
    assert cfg.framework.cosmos25.feature_forward_no_grad
    assert not cfg.framework.cosmos25.early_exit_after_extract
    assert not cfg.framework.cosmos25.cache_projected_prompt_embeds
    assert not cfg.framework.cosmos25.load_text_encoder
    assert cfg.datasets.vla_data.load_future_video_frames
    assert cfg.trainer.loss_scale.future_video == 1.0

    model = torch.nn.Module()
    model.backbone_interface = torch.nn.Module()
    model.backbone_interface.extractor = torch.nn.Module()
    model.backbone_interface.extractor.vae = torch.nn.Linear(2, 2)
    model.backbone_interface.extractor.transformer = torch.nn.Linear(2, 2)
    model.action_model = torch.nn.Linear(2, 2)
    TrainerUtils.configure_trainable_parameters(
        model, cfg.trainer.freeze_modules, cfg.trainer.trainable_modules,
    )
    assert not any(p.requires_grad for p in model.backbone_interface.extractor.vae.parameters())
    assert all(p.requires_grad for p in model.backbone_interface.extractor.transformer.parameters())
    assert all(p.requires_grad for p in model.action_model.parameters())
    groups = build_param_lr_groups(model, cfg)
    assert {g["name"]: g["lr"] for g in groups} == {"backbone_interface": 1e-5, "action_model": 1e-4}


def test_causal_wan_vae_single_frame_batched_matches_zero_padded_loop():
    from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan

    torch.manual_seed(0)
    vae = AutoencoderKLWan(
        base_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        z_dim=4,
    ).eval()
    extractor = _bare_extractor()
    extractor.vae = vae
    extractor.vae_scale_factor_temporal = 4
    extractor.vae_scale_factor_spatial = 8
    extractor.latents_mean = torch.zeros(1, 4, 1, 1, 1)
    extractor.latents_std = torch.ones(1, 4, 1, 1, 1)
    extractor.compile_frozen_backbone = False
    extractor.vae_encode_batch_size = 2

    x1 = torch.randn(4, 3, 1, 32, 32)
    x9 = torch.cat([x1, torch.zeros(4, 3, 8, 32, 32)], dim=2)
    with torch.no_grad():
        ref_moments = torch.cat([vae._encode(v.unsqueeze(0)) for v in x9], dim=0)[:, :, :1]
        fast_b1 = torch.cat(
            [extractor._encode_wan_single_frame_moments(v.unsqueeze(0)) for v in x1], dim=0
        )
        fast_batch = extractor._encode_wan_single_frame_moments(x1)
    torch.testing.assert_close(fast_b1, ref_moments, rtol=0, atol=0)
    torch.testing.assert_close(fast_batch, ref_moments, rtol=1e-5, atol=1e-5)

    with torch.no_grad():
        latents, cond_latents, cond_mask, cond_indicator = extractor.prepare_latents(
            video=x1,
            batch_size=4,
            num_channels_latents=4,
            height=32,
            width=32,
            num_frames_in=1,
            num_frames_out=9,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
    assert latents.shape == (4, 4, 3, 4, 4)
    assert cond_latents.shape == (4, 4, 3, 4, 4)
    assert torch.count_nonzero(cond_latents[:, :, 1:]).item() == 0
    assert torch.all(cond_mask[:, :, :1] == 1)
    assert torch.all(cond_mask[:, :, 1:] == 0)
    assert torch.all(cond_indicator[:, :, :1] == 1)
    assert torch.all(cond_indicator[:, :, 1:] == 0)


def test_ttt_analytic_bmm_inner_gradient_matches_vmap_grad_reference():
    import copy
    import torch.nn.functional as F
    from torch.func import functional_call, grad, vmap
    from DiT4DiT.model.modules.action_model.flow_matching_head.ttt_layer import TTTLayer

    torch.manual_seed(123)
    layer_a = TTTLayer(dim=32, memory_hidden_dim=64, qk_norm=True, out_norm=True)
    layer_b = copy.deepcopy(layer_a)
    tokens_a = torch.randn(3, 10, 32, requires_grad=True)
    tokens_b = tokens_a.detach().clone().requires_grad_(True)
    tmask = torch.tensor(
        [
            [True] * 10,
            [True] * 6 + [False] * 4,
            [False] * 10,
        ]
    )
    umask = torch.tensor([True, True, False])

    out1_a, st1_a = layer_a(tokens_a, None, token_valid_mask=tmask, update_mask=umask)
    out2_a, st2_a = layer_a(out1_a, st1_a, token_valid_mask=tmask, update_mask=umask)
    out2_a.square().mean().backward()

    def run_ref(layer, tokens, state):
        x = torch.where((tmask & umask[:, None])[..., None], tokens, torch.zeros_like(tokens))
        fw = layer._initial_fast_weights(x.shape[0]) if state is None else state[0]
        step = 0 if state is None else state[1]
        q, k, v = layer.to_qkv(x).chunk(3, dim=-1)
        tm = tmask & umask[:, None]
        q = torch.where(tm[..., None], layer._rms_normalize_fp32(q, layer.norm_eps), torch.zeros_like(q))
        k = torch.where(tm[..., None], layer._rms_normalize_fp32(k, layer.norm_eps), torch.zeros_like(k))
        q = layer._apply_temporal_rope(q, step)
        k = layer._apply_temporal_rope(k, step)

        def retrieve_one(w, inp):
            return functional_call(layer.fast_model, w, (inp,), strict=True)

        def inner_loss_one(w, kk, vv, valid):
            pred = retrieve_one(w, kk)
            err = torch.where(valid[:, None], (pred - vv).square(), torch.zeros_like(pred))
            return err.sum() / (valid.sum() * pred.shape[-1]).clamp_min(1)

        grads = vmap(grad(inner_loss_one), in_dims=(0, 0, 0, 0))(fw, k, v, tm)
        lr = layer.inner_lr
        nfw = {
            n: torch.where(
                umask.reshape(x.shape[0], *([1] * (w.ndim - 1))),
                w - lr.to(device=w.device, dtype=w.dtype) * grads[n],
                w,
            )
            for n, w in fw.items()
        }
        mo = vmap(retrieve_one, in_dims=(0, 0))(nfw, q)
        trms = x.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
        mo = layer._rms_normalize_fp32(mo, layer.norm_eps) * trms
        out = x + layer.gate.tanh() * mo
        nstep = (
            step if torch.is_tensor(step) else torch.full((x.shape[0],), step, dtype=torch.long)
        ) + umask.long()
        return out, (nfw, nstep)

    out1_b, st1_b = run_ref(layer_b, tokens_b, None)
    out2_b, st2_b = run_ref(layer_b, out1_b, st1_b)
    out2_b.square().mean().backward()

    torch.testing.assert_close(out2_a, out2_b, rtol=1e-5, atol=1e-6)
    for name in st2_a.fast_weights:
        torch.testing.assert_close(st2_a.fast_weights[name], st2_b[0][name], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tokens_a.grad, tokens_b.grad, rtol=1e-5, atol=1e-6)
    for pa, pb in zip(layer_a.parameters(), layer_b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-5, atol=1e-6)

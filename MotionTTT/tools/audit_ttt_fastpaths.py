"""Read-only model/data equivalence audit; writes results only to --output.

Run in a separate process with CUDA_VISIBLE_DEVICES set to a GPU with spare
memory. Production modules/configuration and the running trainer are untouched.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--prompt-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-fraction", type=float, default=0.35)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(args.checkpoint), "torch": torch.__version__,
              "deterministic_algorithms": True, "scope": "Single GPU, B=1, K=4, full-size trained model"}

    def save(key, result):
        report[key] = result
        (args.output / "results.json").write_text(json.dumps(report, indent=2))
        print(key, json.dumps(result), flush=True)

    torch.set_num_threads(2)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    cfg = OmegaConf.load(ROOT / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml")
    cfg.datasets.vla_data.data_root_dir = str(args.data_root)
    cfg.framework.cosmos25.base_model = str(args.base_model)
    data_cfg = cfg.datasets.vla_data

    from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset
    from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset, sequence_index_path
    from DiT4DiT.model.modules.vlm.Cosmos25 import Cosmos25FeatureExtractor, _Cosmos25_Interface

    print("Loading current dataset metadata and checking all saved K indices", flush=True)
    with (args.output / "dataset.log").open("w") as dataset_log, redirect_stdout(dataset_log):
        current = get_vla_dataset(data_cfg)
        mixture = current.mixture_dataset
        indices = []
        for k in [4, 8, 16, 32, 64, 128, 256]:
            kwargs = dict(sequence_length=k, action_horizon=50, anchor_stride=30,
                          start_stride=30, verify_video_paths=True)
            fresh = LeRobotSequenceDataset(mixture, **kwargs)
            loaded = LeRobotSequenceDataset(mixture, index_path=sequence_index_path(data_cfg, k), **kwargs)
            assert fresh.spans == loaded.spans
            assert fresh.cumulative_window_counts == loaded.cumulative_window_counts
            assert fresh.per_dataset_window_counts == loaded.per_dataset_window_counts
            indices.append({"k": k, "windows": len(loaded), "spans": len(loaded.spans), "equal": True})
    save("indices", {"datasets": len(mixture.datasets), "all_spans_equal": True, "cases": indices})

    def sample(dataset_index, trajectory_id, anchor, future):
        dataset = mixture.datasets[dataset_index]
        old = dataset._delta_indices
        dataset._delta_indices = dict(old)
        for key in dataset.modality_keys["video"]:
            dataset._delta_indices[key] = np.asarray(list(data_cfg.video_delta_indices) if future else [0])
        try:
            return mixture[(dataset_index, trajectory_id, anchor)]
        finally:
            dataset._delta_indices = old

    # Compare actual decoder + transforms, with one representative of each source.
    sources = set()
    frame_results = []
    chosen = None
    for dataset_index, dataset in enumerate(mixture.datasets):
        source = dataset.dataset_path.relative_to(args.data_root / "ttt_pretrain").parts[0]
        if source in sources:
            continue
        eligible = [(int(t), int(n)) for t, n in zip(dataset.trajectory_ids, dataset.trajectory_lengths) if n >= 140]
        if not eligible:
            continue
        sources.add(source)
        trajectory_id = eligible[0][0]
        short = sample(dataset_index, trajectory_id, 0, False)
        full = sample(dataset_index, trajectory_id, 0, True)
        assert torch.equal(short["image"][0], full["image"][0])
        for field in ["action", "action_mask", "state", "state_mask"]:
            assert np.array_equal(short[field], full[field]), (source, field)
        assert short["lang"] == full["lang"]
        frame_results.append({"source": source, "first_frame_equal": True, "labels_equal": True,
                              "short_frames": len(short["image"]), "full_frames": len(full["image"])})
        if source == "OpenTeleVision":
            chosen = (dataset_index, trajectory_id)
    save("future_frame_loading", frame_results)
    assert chosen is not None
    full_samples = [sample(*chosen, anchor, True) for anchor in [0, 30, 60, 90]]
    short_samples = [sample(*chosen, anchor, False) for anchor in [0, 30, 60, 90]]
    save("gpu_sample", {"dataset": str(mixture.datasets[chosen[0]].dataset_path),
                        "episode": chosen[1], "anchors": [0, 30, 60, 90], "B": 1, "K": 4,
                        "image_shape": list(full_samples[0]["image"][0].shape)})

    print("Loading frozen Cosmos/VAE and trained TTT checkpoint without text encoder", flush=True)
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, UniPCMultistepScheduler
    from diffusers.video_processor import VideoProcessor
    from DiT4DiT.model.modules.action_model.ActionDiT import get_action_model
    from DiT4DiT.model.modules.vlm.prompt_cache import ShardedPromptEmbeddingCache

    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)

    def load_part(module, prefix):
        weights = {name[len(prefix):]: value for name, value in state.items() if name.startswith(prefix)}
        module.load_state_dict(weights, strict=True, assign=True)
        return module.to("cuda:0")

    with init_empty_weights():
        transformer = CosmosTransformer3DModel.from_config(
            CosmosTransformer3DModel.load_config(args.base_model / "transformer"))
        vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(args.base_model / "vae"))
    transformer = load_part(transformer, "backbone_interface.extractor.transformer.")
    vae = load_part(vae, "backbone_interface.extractor.vae.")
    torch.manual_seed(123)
    action = get_action_model(cfg)
    action = load_part(action, "action_model.")
    for name, parameter in action.named_parameters():
        parameter.requires_grad_(name == "register_tokens" or ".ttt." in name)
    action.train()
    del state

    extractor = Cosmos25FeatureExtractor.__new__(Cosmos25FeatureExtractor)
    torch.nn.Module.__init__(extractor)
    extractor.transformer = transformer
    extractor.vae = vae
    extractor.config = cfg
    extractor.trainable = False
    extractor.extract_layer = 17
    extractor.max_sequence_length = 512
    extractor.scheduler = UniPCMultistepScheduler.from_pretrained(args.base_model, subfolder="scheduler", local_files_only=True)
    extractor.vae_scale_factor_temporal = 2 ** sum(vae.temperal_downsample)
    extractor.vae_scale_factor_spatial = 2 ** len(vae.temperal_downsample)
    extractor.video_processor = VideoProcessor(vae_scale_factor=extractor.vae_scale_factor_spatial)
    extractor.latents_mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).float()
    extractor.latents_std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).float()
    extractor.cache_projected_prompt_embeds = True
    extractor.projected_prompt_cache_size = 256
    extractor._projected_prompt_cache = OrderedDict()
    extractor.transformer.register_to_config(use_crossattn_projection=False)
    extractor._prompt_cache_store = ShardedPromptEmbeddingCache(
        args.prompt_cache, model_id_or_path=str(args.base_model), revision="diffusers/base/post-trained",
        max_sequence_length=512, lru_size=4)
    extractor._hook_handle = None
    extractor._cached_hidden = []
    extractor._capture_hidden_enabled = True
    extractor._early_exit_armed = False
    extractor.early_exit_after_extract = False
    extractor._register_hook()
    extractor.requires_grad_(False)
    extractor.train()  # Same module mode as the trainer; parameters are frozen.

    interface = _Cosmos25_Interface.__new__(_Cosmos25_Interface)
    torch.nn.Module.__init__(interface)
    interface.extractor = extractor
    interface.config = cfg
    interface.compute_future_video_loss = True
    full_inputs = interface.build_cosmos_inputs(images=[s["image"] for s in full_samples], instructions=[s["lang"] for s in full_samples])
    interface.compute_future_video_loss = False
    short_inputs = interface.build_cosmos_inputs(images=[s["image"] for s in short_samples], instructions=[s["lang"] for s in short_samples])
    assert torch.equal(full_inputs["videos"], short_inputs["videos"])
    save("frozen_contract", {"backbone_trainable_params": sum(p.numel() for p in extractor.parameters() if p.requires_grad),
                             "action_trainable_params": sum(p.numel() for p in action.parameters() if p.requires_grad),
                             "condition_videos_equal": True})

    def seed():
        torch.manual_seed(761)
        torch.cuda.manual_seed(761)

    def rng():
        return (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone())

    def restore(states):
        torch.set_rng_state(states[0])
        torch.cuda.set_rng_state(states[1])

    calls = [0] * len(transformer.transformer_blocks)
    hooks = []
    for index, block in enumerate(transformer.transformer_blocks):
        def count(module, inputs, index=index):
            calls[index] += 1
        hooks.append(block.register_forward_pre_hook(count))

    def backbone_case(name, inputs, early, aux):
        extractor.early_exit_after_extract = early
        calls[:] = [0] * len(calls)
        seed()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = extractor(prompts=inputs["prompts"], videos=inputs["videos"],
                               height=inputs["height"], width=inputs["width"],
                               num_frames_out=9, conditional_frame_timestep=0.0001,
                               gt_future_videos=inputs["future_videos"] if aux else None)
        if aux:
            hidden, _, future_loss = result
        else:
            hidden, future_loss = result, None
        states = rng()
        torch.cuda.synchronize()
        save(name, {"seconds_with_concurrent_training": time.perf_counter()-start,
                    "hidden_shape": list(hidden.shape), "block_calls": list(calls),
                    "future_loss": None if future_loss is None else future_loss.item(),
                    "future_loss_requires_grad": None if future_loss is None else future_loss.requires_grad})
        return hidden, future_loss, states

    # Warm the prompt cache so it does not affect timing comparisons.
    extractor._get_projected_prompt_embeds(full_inputs["prompts"], device=torch.device("cuda:0"), dtype=torch.bfloat16)
    full_h, _, full_rng = backbone_case("full_backbone_no_aux", full_inputs, False, False)
    early_h, _, early_rng = backbone_case("early_exit_no_aux", full_inputs, True, False)
    aux_h, aux_loss, aux_rng = backbone_case("full_backbone_with_aux", full_inputs, False, True)
    short_h, _, short_rng = backbone_case("early_exit_current_frame_only", short_inputs, True, False)

    def difference(left, right):
        return {"exact_equal": torch.equal(left, right), "max_abs_error": (left.float()-right.float()).abs().max().item()}

    save("hidden_comparisons", {"early_vs_full": difference(early_h, full_h),
                                "aux_vs_no_aux": difference(aux_h, full_h),
                                "short_vs_full_frames": difference(short_h, early_h),
                                "early_exit_rng_equal": all(torch.equal(a,b) for a,b in zip(full_rng, early_rng)),
                                "short_frames_rng_equal": all(torch.equal(a,b) for a,b in zip(early_rng, short_rng)),
                                "aux_rng_equal": all(torch.equal(a,b) for a,b in zip(full_rng, aux_rng))})
    assert not aux_loss.requires_grad
    for h in [early_h, aux_h, short_h]:
        assert torch.equal(h, full_h)

    device = torch.device("cuda:0")
    kwargs = {}
    for field in ["action", "action_mask", "state", "state_mask"]:
        tensor = torch.as_tensor(np.stack([s[field] for s in full_samples]), device=device,
                                 dtype=torch.bool if "mask" in field else torch.bfloat16).unsqueeze(0)
        kwargs[{"action": "actions"}.get(field, field)] = tensor
    kwargs["return_diagnostics"] = True
    kwargs["repeated_diffusion_steps"] = 1

    def action_case(hidden, initial_rng, auxiliary=None):
        action.zero_grad(set_to_none=True)
        restore(initial_rng)
        vl = interface._hidden_to_bsd(hidden).unsqueeze(0)
        loss, diagnostics = action.forward_sequence(vl_embs=vl, **kwargs)
        total = loss if auxiliary is None else loss + auxiliary
        total.backward()
        gradients = {name: p.grad.detach().cpu().clone() for name,p in action.named_parameters() if p.requires_grad and p.grad is not None}
        values = {"action_loss": loss.item(), "total_loss": total.item(),
                  "body_loss": diagnostics["body_action_loss"].item(), "head_loss": diagnostics["head_action_loss"].item(),
                  "gradient_tensors": len(gradients)}
        action.zero_grad(set_to_none=True)
        return values, gradients

    base_values, base_grads = action_case(full_h, full_rng)
    comparisons = {}
    for name, hidden, auxiliary in [("baseline_repeat", full_h, None), ("early_exit", early_h, None), ("auxiliary_enabled_matched_action_rng", aux_h, aux_loss),
                                    ("current_frame_only", short_h, None)]:
        values, gradients = action_case(hidden, full_rng, auxiliary)
        assert gradients.keys() == base_grads.keys()
        max_error = max((gradients[n].float()-base_grads[n].float()).abs().max().item() for n in gradients)
        comparisons[name] = {**values, "gradient_max_abs_error": max_error,
                             "all_gradients_exact_equal": all(torch.equal(gradients[n],base_grads[n]) for n in gradients)}
        save("action_gradients_in_progress", {"baseline": base_values, "comparisons": comparisons})
    shifted_values, shifted_grads = action_case(aux_h, aux_rng, aux_loss)
    shifted_error = max((shifted_grads[n].float()-base_grads[n].float()).abs().max().item() for n in base_grads)
    save("action_gradients", {"baseline": base_values, "matched_rng": comparisons,
                              "auxiliary_enabled_natural_rng": {**shifted_values, "gradient_max_abs_error": shifted_error}})
    assert all(c["gradient_max_abs_error"] == 0.0 for c in comparisons.values())
    for hook in hooks:
        hook.remove()
    save("gpu_memory", {"max_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                        "max_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
                        "memory_limit_fraction": args.memory_fraction})
    save("completed", True)


if __name__ == "__main__":
    main()

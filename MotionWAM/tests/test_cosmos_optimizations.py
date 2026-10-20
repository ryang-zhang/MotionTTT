"""CPU checks with real tiny Cosmos blocks, including loss and gradient equivalence."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "DiT4DiT/model/modules/vlm/Cosmos25.py"
spec = importlib.util.spec_from_file_location("optimized_cosmos_test", PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Extractor = module.Cosmos25FeatureExtractor


def extractor(transformer):
    value = Extractor.__new__(Extractor)
    torch.nn.Module.__init__(value)
    value.transformer = transformer
    value.extract_layer = 17
    value.feature_forward_no_grad = False
    value.feature_early_exit = False
    value._stop_at_feature_layer = False
    value._cached_hidden = []
    value._capture_hidden_enabled = True
    value._hook_handle = None
    value._register_hook()
    return value


class OptimizationTests(unittest.TestCase):
    def test_real_cosmos_feature_video_loss_and_gradients(self):
        from diffusers import CosmosTransformer3DModel
        torch.manual_seed(7)
        model = CosmosTransformer3DModel(
            num_attention_heads=2, attention_head_dim=16, num_layers=28,
            in_channels=5, out_channels=4, mlp_ratio=2, adaln_lora_dim=4,
            text_embed_dim=8, encoder_hidden_states_channels=8,
            use_crossattn_projection=False, max_size=(4, 8, 8),
        )
        baseline, optimized = extractor(model), extractor(copy.deepcopy(model))
        # deepcopy also copies registered hooks, so register only the optimized owner's hook.
        for block in optimized.transformer.transformer_blocks:
            block._forward_hooks.clear()
        optimized._register_hook()
        optimized.feature_forward_no_grad = True
        optimized.feature_early_exit = True
        inputs = dict(
            hidden_states=torch.randn(1, 4, 2, 4, 4),
            condition_mask=torch.zeros(1, 1, 2, 4, 4),
            timestep=torch.full((1, 1, 2, 1, 1), 0.995),
            encoder_hidden_states=torch.randn(1, 4, 8),
            padding_mask=torch.zeros(1, 1, 4, 4), return_dict=False,
        )
        counts, grad_enabled = [0, 0], [[], []]
        handles = []
        for index, item in enumerate([baseline, optimized]):
            for block in item.transformer.transformer_blocks:
                def count(mod, inp, index=index):
                    counts[index] += 1
                    grad_enabled[index].append(torch.is_grad_enabled())
                handles.append(block.register_forward_pre_hook(count))
        base_out = baseline._feature_transformer_forward(detach=True, need_generate=False, **inputs)
        opt_out = optimized._feature_transformer_forward(detach=True, need_generate=False, **inputs)
        self.assertIsNotNone(base_out)
        self.assertIsNone(opt_out)
        self.assertEqual(counts, [28, 18])
        self.assertTrue(all(grad_enabled[0]))
        self.assertFalse(any(grad_enabled[1]))
        torch.testing.assert_close(baseline._cached_hidden[-1], optimized._cached_hidden[-1], rtol=0, atol=0)
        self.assertFalse(optimized._cached_hidden[-1].requires_grad)
        target = torch.randn_like(base_out)
        for item in [baseline, optimized]:
            item._capture_hidden_enabled = False
        a = baseline.transformer(**inputs)[0]
        b = optimized.transformer(**inputs)[0]
        loss_a = (a - target).square().mean()
        loss_b = (b - target).square().mean()
        loss_a.backward()
        loss_b.backward()
        torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
        nonzero = []
        for (name, p), (_, q) in zip(baseline.transformer.named_parameters(), optimized.transformer.named_parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                if p.grad.abs().sum() > 0:
                    nonzero.append(name)
        self.assertTrue(any("transformer_blocks.0." in name for name in nonzero))
        self.assertTrue(any("transformer_blocks.27." in name for name in nonzero))
        self.assertFalse(optimized._stop_at_feature_layer)
        # Generation and differentiable feature requests must not take the early-exit path.
        for detach, generate in [(True, True), (False, False)]:
            optimized._capture_hidden_enabled = True
            optimized._cached_hidden.clear()
            count_before = counts[1]
            result = optimized._feature_transformer_forward(detach=detach, need_generate=generate, **inputs)
            self.assertIsNotNone(result)
            self.assertTrue(result.requires_grad)
            self.assertEqual(counts[1] - count_before, 28)
        for handle in handles:
            handle.remove()

    def test_prompt_cache_batch_order_missing_prompt_and_no_state_duplication(self):
        value = extractor(torch.nn.Linear(2, 2))
        value.model_id_or_path = "/tmp/cosmos-test-model"
        value.max_sequence_length = 3
        value.config = OmegaConf.create({})
        value._prompt_to_index = {}
        value.register_buffer("_prompt_cache_embeddings", None, persistent=False)
        embeds = torch.arange(24).reshape(2, 3, 4).float()
        payload = dict(format_version=1, model_path=value.model_id_or_path, max_sequence_length=3,
                       text_encoder_cast_policy="parameters_and_buffers_bfloat16",
                       prompts=["task A", "task B"], embeddings=embeds)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.pt"
            torch.save(payload, path)
            value.load_prompt_embedding_cache(path)
            actual, _ = value.encode_prompt(["task B", "task A", "task B"], device=torch.device("cpu"))
            torch.testing.assert_close(actual, embeds[[1, 0, 1]])
            repeated, _ = value.encode_prompt("task B", num_videos_per_prompt=2, device=torch.device("cpu"))
            torch.testing.assert_close(repeated, embeds[[1, 1]])
            with self.assertRaises(KeyError):
                value.encode_prompt("unknown", device=torch.device("cpu"))
            with self.assertRaises(ValueError):
                value.encode_prompt("task A", max_sequence_length=9, device=torch.device("cpu"))
            self.assertNotIn("_prompt_cache_embeddings", value.state_dict())
            payload["max_sequence_length"] = 9
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                value.load_prompt_embedding_cache(path)

    def test_early_exit_does_not_swallow_errors_and_restores_flag(self):
        class Faulty(torch.nn.Module):
            def forward(self, **kwargs):
                raise RuntimeError("sentinel runtime error")
        value = extractor(Faulty())
        value.feature_early_exit = True
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            value._feature_transformer_forward(detach=True, need_generate=False)
        self.assertFalse(value._stop_at_feature_layer)

    def test_full_and_cached_checkpoint_strict_roundtrip_and_cache_binding(self):
        from deepspeed.checkpoint.utils import clone_tensors_for_torch_save
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            original = extractor(torch.nn.Linear(2, 2))
            original.text_encoder = torch.nn.Linear(2, 3)
            checkpoint = directory / "original.pt"
            torch.save(original.state_dict(), checkpoint)
            stat = checkpoint.stat()
            payload = dict(
                format_version=1, model_path="/tmp/cosmos-test-model", max_sequence_length=3,
                text_encoder_cast_policy="parameters_and_buffers_bfloat16",
                prompts=["task A"], embeddings=torch.randn(1, 3, 4),
                source_checkpoint=dict(path=str(checkpoint), size=stat.st_size, mtime_ns=stat.st_mtime_ns),
            )
            cache = directory / "cache.pt"
            torch.save(payload, cache)

            def cached(path=cache):
                value = extractor(torch.nn.Linear(2, 2))
                value.text_encoder = None
                value.model_id_or_path = payload["model_path"]
                value.max_sequence_length = 3
                value.config = OmegaConf.create({})
                value.register_buffer("_prompt_cache_embeddings", None, persistent=False)
                value.load_prompt_embedding_cache(path)
                return value

            value = cached()
            value.set_prompt_cache_checkpoint_source(checkpoint)
            result = value.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
            self.assertEqual(result.missing_keys, [])
            torch.testing.assert_close(value.transformer.weight, original.transformer.weight)
            compact = directory / "compact.pt"
            state = clone_tensors_for_torch_save(value.state_dict())
            self.assertIn("_prompt_cache_sha256", state)
            self.assertNotIn("_prompt_cache_embeddings", state)
            self.assertFalse(any(key.startswith("text_encoder.") for key in state))
            torch.save(state, compact)
            restored = cached()
            restored.set_prompt_cache_checkpoint_source(compact)
            restored.load_state_dict(torch.load(compact, weights_only=True), strict=True)
            torch.testing.assert_close(restored.transformer.weight, value.transformer.weight)
            payload["embeddings"] = payload["embeddings"] + 1
            other_cache = directory / "wrong-cache.pt"
            torch.save(payload, other_cache)
            with self.assertRaisesRegex(RuntimeError, "fingerprint"):
                cached(other_cache).load_state_dict(state, strict=True)
            with self.assertRaisesRegex(RuntimeError, "requires its matching"):
                original.load_state_dict(state, strict=False)
            invalid = dict(state)
            invalid.pop("transformer.weight")
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                cached().load_state_dict(invalid, strict=True)
            with self.assertRaisesRegex(RuntimeError, "source checkpoint"):
                cached().load_state_dict(original.state_dict(), strict=False)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)

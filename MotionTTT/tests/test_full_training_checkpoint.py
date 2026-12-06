"""Full resume must reproduce data, stochastic loss, AdamW and scheduler state."""
from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from DiT4DiT.training.train import VLATrainer
from DiT4DiT.training.trainer_utils.full_checkpoint import resolve_full_checkpoint


class NoisyDataset(Dataset):
    def __len__(self):
        return 31

    def __getitem__(self, index):
        # Exercise augmentation in the main process AND in prefetched workers.
        jitter = random.random() + np.random.rand() + torch.rand(()).item()
        return {"index": index, "x": torch.tensor([index / 31, jitter], dtype=torch.float32)}


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(0.2), torch.nn.Linear(4, 1))

    def forward(self, batch):
        prediction = self.layers(batch["x"])
        noise = torch.randn_like(prediction) + random.random() + np.random.rand()
        return {"action_loss": (prediction - noise).square().mean()}


def make_trainer(root, workers=0):
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=2,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42),
    )
    cfg = OmegaConf.create({
        "output_dir": str(root), "seed": 42, "framework": {"name": "tiny"},
        "datasets": {"vla_data": {"per_device_batch_size": 2, "num_workers": workers}},
        "trainer": {"gradient_accumulation_steps": 2, "gradient_clipping": 1.0,
                    "save_interval": 2, "full_state_every_n_checkpoints": 2},
    })
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)
    loader = DataLoader(NoisyDataset(), batch_size=2, shuffle=True, num_workers=workers)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    # Warm optional backend imports on every rank before the RNG comparison.
    # Production DeepSpeed training has already imported them during prepare.
    accelerator.unwrap_model(model)
    trainer = VLATrainer(cfg, model, loader, optimizer, scheduler, accelerator)
    trainer.checkpoint_dir = str(root / "checkpoints")
    Path(trainer.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    accelerator.register_for_checkpointing(scheduler)
    return trainer


def advance(trainer, target):
    seen, losses = [], []
    while trainer.completed_steps < target:
        batch = trainer._get_next_batch()
        seen.append(("train", batch["index"].tolist(), batch["x"].tolist()))
        metrics = trainer._train_step(batch)
        losses.append(metrics["action_dit_loss"])
        if trainer.accelerator.sync_gradients:
            trainer.completed_steps += 1
            if trainer.completed_steps % 2 == 0:
                # The production evaluator consumes the same iterator too.
                batch = trainer._get_next_batch()
                seen.append(("eval", batch["index"].tolist(), batch["x"].tolist()))
    return seen, losses


def assert_nested_equal(actual, expected):
    if torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_nested_equal(a, b)
    else:
        assert actual == expected, (actual, expected)


def check_round_trip(root, workers):
    set_seed(42)
    original = make_trainer(root, workers)
    original._create_data_iterators()
    advance(original, 4)
    # Goes through the real lightweight-checkpoint call and its full-state cadence.
    original._save_checkpoint()
    path = resolve_full_checkpoint(root)
    assert path.name == "steps_4"
    assert (path / f"data_state_rank_{original.accelerator.process_index}.pt").is_file()
    assert (root / "checkpoints/steps_4_pytorch_model.pt").is_file()
    expected_seen, expected_losses = advance(original, 9)
    expected_weights = copy.deepcopy(original.accelerator.unwrap_model(original.model).state_dict())
    expected_optimizer = copy.deepcopy(original.optimizer.state_dict())
    expected_scheduler = copy.deepcopy(original.lr_scheduler.state_dict())
    expected_rng = (random.random(), np.random.rand(), torch.rand(3))
    original.vla_iter.close()

    set_seed(987)  # Ensure initialization and accidental RNG reset cannot pass.
    resumed = make_trainer(root, workers)
    resumed._resume_full_checkpoint = path
    resumed._restore_full_checkpoint()
    assert resumed.completed_steps == 4
    resumed._create_data_iterators()
    seen, losses = advance(resumed, 9)
    assert seen == expected_seen
    assert losses == expected_losses
    assert_nested_equal(resumed.accelerator.unwrap_model(resumed.model).state_dict(), expected_weights)
    assert_nested_equal(resumed.optimizer.state_dict(), expected_optimizer)
    assert_nested_equal(resumed.lr_scheduler.state_dict(), expected_scheduler)
    assert_nested_equal((random.random(), np.random.rand(), torch.rand(3)), expected_rng)
    resumed.vla_iter.close()
    return resumed


@pytest.mark.parametrize("workers", [0, 2])
def test_full_resume_reproduces_stochastic_training_and_worker_prefetch(tmp_path, workers):
    resumed = check_round_trip(tmp_path, workers)
    resumed.config.trainer.gradient_accumulation_steps = 3
    with pytest.raises(ValueError, match="same GPU count"):
        resumed._restore_full_checkpoint()


def _distributed_worker(rank, root, store):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29671")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    try:
        check_round_trip(Path(root), workers=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_full_resume_on_all_distributed_ranks(tmp_path):
    mp.spawn(_distributed_worker, args=(str(tmp_path), str(tmp_path / "store")), nprocs=2, join=True)


def test_only_tenth_weight_checkpoint_is_a_full_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.config.trainer.save_interval = 92
    trainer.config.trainer.full_state_every_n_checkpoints = 10
    for step in (0, 92, 828, 1012):
        trainer.completed_steps = step
        assert not trainer._full_checkpoint_due()
    for step in (920, 1840):
        trainer.completed_steps = step
        assert trainer._full_checkpoint_due()
    trainer.accelerator.gradient_state._set_sync_gradients(False)
    try:
        with pytest.raises(RuntimeError, match="completed optimizer step"):
            trainer._save_full_checkpoint()
    finally:
        trainer.accelerator.gradient_state._set_sync_gradients(True)


def test_latest_resume_ignores_uncommitted_and_weights_only_checkpoints(tmp_path):
    root = tmp_path / "checkpoints/full_state"
    for name in ("steps_920", "steps_1840", "steps_2760", ".steps_3680.incomplete"):
        (root / name).mkdir(parents=True)
    for name in ("steps_920", "steps_1840", ".steps_3680.incomplete"):
        (root / name / "training_state.json").write_text(json.dumps({"completed_steps": 1}))
    assert resolve_full_checkpoint(tmp_path).name == "steps_1840"
    with pytest.raises(FileNotFoundError, match="Not a completed full checkpoint"):
        resolve_full_checkpoint(tmp_path, root / "steps_2760")
    with pytest.raises(FileNotFoundError, match="No completed full checkpoint"):
        resolve_full_checkpoint(tmp_path / "new_run")


def test_full_launcher_resumes_existing_run_and_never_restarts_silently(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    run_id = "resume_launcher_test"
    point = tmp_path / run_id / "checkpoints/full_state/steps_920"
    point.mkdir(parents=True)
    (point / "training_state.json").write_text("{}\n")
    env = dict(os.environ, DRY_RUN="1", PYTHON_BIN=sys.executable,
               RUN_ROOT_DIR=str(tmp_path), RUN_ID=run_id)
    for key in ("RESUME_RUN_ID", "RESUME_FROM_CHECKPOINT", "CONFIG_YAML"):
        env.pop(key, None)
    command = ["bash", str(repo / "train_g1_dex3_head_ttt_full.sh")]
    result = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0 and "Refusing to reuse existing output directory" in result.stderr
    env["RESUME_RUN_ID"] = run_id
    result = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert "--trainer.is_resume true" in result.stdout
    assert f"--trainer.resume_from_checkpoint {point}" in result.stdout
    env["RESUME_FROM_CHECKPOINT"] = str(point.parent / "steps_1840")
    result = subprocess.run(command, cwd=repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0 and "Not a completed full checkpoint" in result.stderr

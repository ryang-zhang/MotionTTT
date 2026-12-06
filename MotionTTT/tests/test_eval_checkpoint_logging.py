"""MSE must be logged at checkpoints and for the opt-in final evaluation."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import DiT4DiT.training.train as train_module
from DiT4DiT.training.train import VLATrainer


@pytest.mark.parametrize(
    "last_step,video_only,expected_evals",
    [(7, False, [3, 6, 7]), (6, False, [3, 6]), (7, True, [])],
)
def test_eval_logging_matches_saved_weights_and_final_model(
    monkeypatch, last_step, video_only, expected_evals
):
    events, logs = [], []
    trainer = object.__new__(VLATrainer)
    trainer.config = OmegaConf.create({"run_id": "test", "trainer": {
        "max_train_steps": last_step, "eval_interval": 3, "eval_at_end": True,
        "save_interval": 3, "logging_frequency": 2, "gradient_accumulation_steps": 1,
    }})
    trainer.completed_steps = 0
    trainer.model = SimpleNamespace(video_fm_only=video_only, version=0)
    trainer.accelerator = SimpleNamespace(
        sync_gradients=True, is_local_main_process=False, unwrap_model=lambda model: model
    )
    trainer.optimizer = SimpleNamespace(param_groups=[{"name": "action_model"}])
    trainer.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    trainer.vla_train_dataloader = [None] * 10
    trainer._log_training_config = lambda: None
    trainer._create_data_iterators = lambda: None
    trainer._get_next_batch = lambda: None
    trainer._log_rss_per_rank = lambda: None
    trainer._get_rss_gb = lambda: None

    def train_step(_):
        trainer.model.version += 1
        return {"action_dit_loss": 1.0}

    def evaluate(metrics):
        events.append(("eval", trainer.completed_steps, trainer.model.version))
        metrics["mse_score"] = float(trainer.model.version)
        metrics["mse_last_two_anchors"] = float(trainer.model.version + 0.5)
        return metrics

    trainer._train_step = train_step
    trainer.eval_action_model = evaluate
    trainer._save_checkpoint = lambda: events.append(("save", trainer.completed_steps, trainer.model.version))
    trainer._finalize_training = lambda: events.append(("final", trainer.completed_steps, trainer.model.version))
    monkeypatch.setattr(train_module, "tqdm", lambda **kwargs: SimpleNamespace(update=lambda _: None))
    monkeypatch.setattr(train_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train_module.wandb, "log", lambda metrics, step: logs.append((step, dict(metrics))))
    monkeypatch.setattr(train_module, "logger", SimpleNamespace(info=lambda *args, **kwargs: None))

    trainer.train()

    assert [step for kind, step, _ in events if kind == "eval"] == expected_evals
    assert [step for kind, step, _ in events if kind == "save"] == list(range(3, last_step + 1, 3))
    assert events[-1] == ("final", last_step, last_step)
    assert all(step == version for _, step, version in events)
    mse_logs = [(step, metrics["mse_score"]) for step, metrics in logs if "mse_score" in metrics]
    assert mse_logs == [(step, float(step)) for step in expected_evals]
    assert len({step for step, _ in logs}) == len(logs)
    for step in expected_evals:
        if step % 3 == 0:
            assert events.index(("eval", step, step)) < events.index(("save", step, step))


def test_experiment_evaluates_each_epoch_independently_of_saves():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_full.yaml"
    cfg = OmegaConf.load(path)
    assert cfg.trainer.eval_interval == 1
    assert cfg.trainer.eval_interval_unit == "epoch"
    assert cfg.trainer.save_interval == 600
    assert cfg.trainer.eval_at_end is True


def test_epoch_logging_follows_actual_cursor_with_partial_accumulation(monkeypatch):
    events, logs = [], []
    trainer = object.__new__(VLATrainer)
    trainer.config = OmegaConf.create({"run_id": "test", "trainer": {
        "max_train_steps": 8, "eval_interval": 1, "eval_interval_unit": "epoch",
        "eval_at_end": True, "save_interval": 4, "logging_frequency": 2,
        "gradient_accumulation_steps": 4,
    }})
    trainer.completed_steps = 0
    trainer.vla_epoch_count = 0
    trainer.vla_batches_in_epoch = 0
    trainer.model = SimpleNamespace(video_fm_only=False, version=0)
    trainer.accelerator = SimpleNamespace(
        sync_gradients=False, is_local_main_process=False, unwrap_model=lambda model: model
    )
    trainer.optimizer = SimpleNamespace(param_groups=[{"name": "action_model"}])
    trainer.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    trainer.vla_train_dataloader = [None] * 10
    trainer._log_training_config = lambda: None
    trainer._create_data_iterators = lambda: None
    trainer._log_rss_per_rank = lambda: None
    trainer._get_rss_gb = lambda: None
    microbatches = 0

    def get_batch():
        if trainer.vla_batches_in_epoch == len(trainer.vla_train_dataloader):
            trainer.vla_epoch_count += 1
            trainer.vla_batches_in_epoch = 0
        trainer.vla_batches_in_epoch += 1
        return None

    def train_step(_):
        nonlocal microbatches
        microbatches += 1
        trainer.accelerator.sync_gradients = (
            microbatches == 4 or trainer.vla_batches_in_epoch == len(trainer.vla_train_dataloader)
        )
        if trainer.accelerator.sync_gradients:
            trainer.model.version += 1
            microbatches = 0
        return {"action_dit_loss": 1.0}

    def evaluate(metrics):
        events.append(("eval", trainer.completed_steps))
        get_batch()  # eval_action_model consumes a batch from the same loader.
        metrics["mse_score"] = float(trainer.model.version)
        return metrics

    trainer._get_next_batch = get_batch
    trainer._train_step = train_step
    trainer.eval_action_model = evaluate
    trainer._save_checkpoint = lambda: events.append(("save", trainer.completed_steps))
    trainer._finalize_training = lambda: events.append(("final", trainer.completed_steps))
    monkeypatch.setattr(train_module, "tqdm", lambda **kwargs: SimpleNamespace(update=lambda _: None))
    monkeypatch.setattr(train_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train_module.wandb, "log", lambda metrics, step: logs.append((step, dict(metrics))))
    monkeypatch.setattr(train_module, "logger", SimpleNamespace(info=lambda *args, **kwargs: None))

    trainer.train()

    assert events == [("eval", 3), ("save", 4), ("eval", 6), ("eval", 8), ("save", 8), ("final", 8)]
    assert [step for step, _ in logs] == [3, 6, 8]
    assert [metrics["epoch"] for _, metrics in logs] == [1.0, 2.0, 2.9]
    assert [metrics["mse_score"] for _, metrics in logs] == [3.0, 6.0, 8.0]
    assert all("action_dit_loss" in metrics for _, metrics in logs)


def test_epoch_cursor_resets_without_full_checkpointing():
    trainer = object.__new__(VLATrainer)
    trainer.vla_train_dataloader = ["first", "second"]
    trainer.vla_iter = iter([])
    trainer.vla_epoch_count = 0
    trainer.vla_batches_in_epoch = 2
    trainer._full_checkpoint_interval = lambda: 0

    assert trainer._get_next_batch() == "first"
    assert trainer.vla_epoch_count == 1
    assert trainer.vla_batches_in_epoch == 1


def test_epoch_schedule_with_real_accelerate_loader(monkeypatch):
    import torch
    from accelerate import Accelerator
    from torch.utils.data import DataLoader, TensorDataset

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=4)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.param_groups[0]["name"] = "action_model"
    loader = DataLoader(TensorDataset(torch.arange(10, dtype=torch.float32).reshape(-1, 1)), batch_size=1)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    trainer = object.__new__(VLATrainer)
    trainer.config = OmegaConf.create({"run_id": "test", "trainer": {
        "max_train_steps": 8, "eval_interval": 1, "eval_interval_unit": "epoch",
        "eval_at_end": True, "save_interval": 4, "logging_frequency": 2,
        "gradient_accumulation_steps": 4,
    }})
    trainer.completed_steps = 0
    trainer.vla_epoch_count = 0
    trainer.vla_batches_in_epoch = 0
    trainer.vla_train_dataloader = loader
    trainer.model = model
    trainer.optimizer = optimizer
    trainer.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    trainer.accelerator = accelerator
    trainer._resume_data_state = None
    trainer._full_checkpoint_interval = lambda: 0
    trainer._log_training_config = lambda: None
    trainer._log_rss_per_rank = lambda: None
    trainer._get_rss_gb = lambda: None
    trainer._save_checkpoint = lambda: None
    trainer._finalize_training = lambda: None
    logs = []

    def train_step(batch):
        with accelerator.accumulate(model):
            loss = model(batch[0]).square().mean()
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                optimizer.step()
                optimizer.zero_grad()
        return {"action_dit_loss": loss.item()}

    def evaluate(metrics):
        trainer._get_next_batch()
        metrics["mse_score"] = 0.0
        return metrics

    trainer._train_step = train_step
    trainer.eval_action_model = evaluate
    monkeypatch.setattr(train_module, "tqdm", lambda **kwargs: SimpleNamespace(update=lambda _: None, set_postfix=lambda _: None))
    monkeypatch.setattr(train_module.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(train_module.wandb, "log", lambda metrics, step: logs.append((step, dict(metrics))))
    monkeypatch.setattr(train_module, "logger", SimpleNamespace(info=lambda *args, **kwargs: None))

    trainer.train()

    assert [step for step, _ in logs] == [3, 6, 8]
    assert [metrics["epoch"] for _, metrics in logs] == [1.0, 2.0, 2.9]
    assert all("mse_score" in metrics and "action_dit_loss" in metrics for _, metrics in logs)

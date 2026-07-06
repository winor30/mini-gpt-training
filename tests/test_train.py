import numpy as np
import torch

from mini_gpt_training.model import GPTConfig, GPTLanguageModel
from mini_gpt_training.train import (
    TrainingConfig,
    TrainingState,
    latest_checkpoint,
    learning_rate_for_step,
    load_checkpoint,
    save_checkpoint,
    train_model,
)


def tiny_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=128,
        context_length=8,
        n_layers=1,
        d_model=16,
        n_heads=4,
        d_ff=32,
        dropout=0.0,
    )


def write_tokens(path, count: int = 128) -> None:
    (np.arange(count, dtype=np.uint16) % 128).tofile(path)


def test_checkpoint_save_and_load_restores_state_optimizer_and_metadata(tmp_path) -> None:
    torch.manual_seed(0)
    model = GPTLanguageModel(tiny_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        training_state=TrainingState(step=3, consumed_tokens=96),
        metadata={"case": "unit"},
        scheduler_state={"current_lr": 0.001},
    )
    restored_model = GPTLanguageModel(tiny_config())
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.001)
    checkpoint = load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        map_location="cpu",
    )

    assert checkpoint.training_state == TrainingState(step=3, consumed_tokens=96)
    assert checkpoint.metadata == {"case": "unit"}
    assert checkpoint.scheduler_state == {"current_lr": 0.001}
    for original, restored in zip(model.parameters(), restored_model.parameters(), strict=True):
        torch.testing.assert_close(original, restored)


def test_checkpoint_load_restores_cpu_rng_when_checkpoint_loaded_to_other_device(tmp_path, monkeypatch) -> None:
    torch.manual_seed(0)
    model = GPTLanguageModel(tiny_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        training_state=TrainingState(step=3, consumed_tokens=96),
    )
    checkpoint = torch.load(path, weights_only=False)

    class FakeMappedTensor:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor

        def cpu(self) -> torch.Tensor:
            return self.tensor

    checkpoint["rng_state"]["torch"] = FakeMappedTensor(checkpoint["rng_state"]["torch"])
    monkeypatch.setattr(
        "mini_gpt_training.train.torch.load",
        lambda *args, **kwargs: checkpoint,
    )
    restored_model = GPTLanguageModel(tiny_config())
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.001)

    restored = load_checkpoint(
        path,
        model=restored_model,
        optimizer=restored_optimizer,
        map_location="cuda",
    )

    assert restored.training_state == TrainingState(step=3, consumed_tokens=96)


def test_resume_starts_from_saved_checkpoint_state(tmp_path) -> None:
    train_bin = tmp_path / "train.bin"
    write_tokens(train_bin)
    checkpoint_dir = tmp_path / "checkpoints"

    first = train_model(
        TrainingConfig(
            train_bin=train_bin,
            val_bin=None,
            checkpoint_dir=checkpoint_dir,
            steps=1,
            seq_len=8,
            micro_batch_size=2,
            grad_accum_steps=1,
            checkpoint_interval_steps=1,
            model_config=tiny_config(),
        )
    )
    assert first.final_state.step == 1
    assert latest_checkpoint(checkpoint_dir) is not None

    resumed = train_model(
        TrainingConfig(
            train_bin=train_bin,
            val_bin=None,
            checkpoint_dir=checkpoint_dir,
            steps=3,
            seq_len=8,
            micro_batch_size=2,
            grad_accum_steps=1,
            checkpoint_interval_steps=1,
            resume=True,
            model_config=tiny_config(),
        )
    )

    assert resumed.final_state.step == 3
    assert resumed.final_state.consumed_tokens == first.final_state.consumed_tokens + 32


def test_learning_rate_uses_warmup_then_cosine_decay() -> None:
    warmup_lr = learning_rate_for_step(
        0,
        learning_rate=1.0,
        min_learning_rate=0.1,
        warmup_steps=4,
        lr_decay_steps=10,
    )
    peak_lr = learning_rate_for_step(
        4,
        learning_rate=1.0,
        min_learning_rate=0.1,
        warmup_steps=4,
        lr_decay_steps=10,
    )
    final_lr = learning_rate_for_step(
        10,
        learning_rate=1.0,
        min_learning_rate=0.1,
        warmup_steps=4,
        lr_decay_steps=10,
    )

    assert warmup_lr == 0.2
    assert peak_lr == 1.0
    assert final_lr == 0.1


def test_checkpoint_rotation_keeps_last_n(tmp_path) -> None:
    train_bin = tmp_path / "train.bin"
    write_tokens(train_bin, count=512)
    checkpoint_dir = tmp_path / "checkpoints"

    train_model(
        TrainingConfig(
            train_bin=train_bin,
            val_bin=None,
            checkpoint_dir=checkpoint_dir,
            steps=4,
            seq_len=8,
            micro_batch_size=2,
            grad_accum_steps=1,
            checkpoint_interval_steps=1,
            checkpoint_keep_last=2,
            model_config=tiny_config(),
        )
    )

    assert [path.name for path in sorted(checkpoint_dir.glob("step_*.pt"))] == [
        "step_000003.pt",
        "step_000004.pt",
    ]


def test_training_records_validation_loss_when_eval_enabled(tmp_path) -> None:
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    write_tokens(train_bin, count=256)
    write_tokens(val_bin, count=256)

    result = train_model(
        TrainingConfig(
            train_bin=train_bin,
            val_bin=val_bin,
            checkpoint_dir=tmp_path / "checkpoints",
            steps=2,
            seq_len=8,
            micro_batch_size=2,
            grad_accum_steps=1,
            checkpoint_interval_steps=2,
            eval_interval_steps=1,
            eval_iters=2,
            model_config=tiny_config(),
        )
    )

    assert len(result.val_losses) == 2
    assert result.final_val_loss is not None
    assert result.final_val_loss > 0

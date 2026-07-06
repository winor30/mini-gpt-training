from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import math
import time
from typing import Any

import numpy as np
import torch

from mini_gpt_training.data import Batch, get_memmap_batch, load_token_bin
from mini_gpt_training.model import GPT2_SMALL_CONFIG, GPTConfig, GPTLanguageModel
from mini_gpt_training.monitor import HealthCheckConfig, HealthCheckResult, TrainingMetrics, check_training_health


@dataclass(frozen=True)
class TrainingConfig:
    train_bin: Path
    val_bin: Path | None
    checkpoint_dir: Path
    steps: int
    seq_len: int = 1_024
    micro_batch_size: int = 2
    grad_accum_steps: int = 1
    learning_rate: float = 3e-4
    min_learning_rate: float | None = None
    warmup_steps: int = 0
    lr_decay_steps: int | None = None
    max_grad_norm: float = 1.0
    mixed_precision: str = "none"
    checkpoint_interval_steps: int = 100
    checkpoint_keep_last: int = 0
    eval_interval_steps: int = 0
    eval_iters: int = 10
    seed: int = 0
    resume: bool = False
    model_config: GPTConfig = GPT2_SMALL_CONFIG


@dataclass(frozen=True)
class TrainingState:
    step: int
    consumed_tokens: int


@dataclass(frozen=True)
class CheckpointState:
    training_state: TrainingState
    metadata: dict[str, Any]
    scheduler_state: dict[str, Any]


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float


@dataclass(frozen=True)
class TrainingRunResult:
    final_checkpoint_path: Path
    final_state: TrainingState
    losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    grad_norms: tuple[float, ...]
    health_checks: tuple[HealthCheckResult, ...]
    tokens_per_second: float
    device: str
    peak_memory_bytes: int | None
    mixed_precision: str

    @property
    def max_grad_norm(self) -> float:
        return max(self.grad_norms, default=0.0)

    @property
    def final_loss(self) -> float:
        return self.losses[-1]

    @property
    def final_val_loss(self) -> float | None:
        return self.val_losses[-1] if self.val_losses else None

    @property
    def health_reasons(self) -> tuple[str, ...]:
        return tuple(reason for result in self.health_checks for reason in result.reasons)


def mixed_precision_dtype(name: str) -> torch.dtype | None:
    if name == "none":
        return None
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError("mixed_precision must be one of: none, fp16, bf16")


def learning_rate_for_step(
    step: int,
    *,
    learning_rate: float,
    min_learning_rate: float,
    warmup_steps: int,
    lr_decay_steps: int,
) -> float:
    if step < 0:
        raise ValueError("step must be non-negative")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if min_learning_rate < 0:
        raise ValueError("min_learning_rate must be non-negative")
    if min_learning_rate > learning_rate:
        raise ValueError("min_learning_rate must not exceed learning_rate")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if lr_decay_steps < 1:
        raise ValueError("lr_decay_steps must be positive")
    if warmup_steps >= lr_decay_steps:
        raise ValueError("warmup_steps must be smaller than lr_decay_steps")

    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * (step + 1) / (warmup_steps + 1)
    if step >= lr_decay_steps:
        return min_learning_rate

    decay_ratio = (step - warmup_steps) / (lr_decay_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (learning_rate - min_learning_rate)


def apply_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    training_state: TrainingState,
    metadata: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_state": {
            "step": training_state.step,
            "consumed_tokens": training_state.consumed_tokens,
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
        },
        "metadata": metadata or {},
        "scheduler_state": scheduler_state or {},
    }
    if torch.cuda.is_available():
        payload["rng_state"]["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    map_location: str | torch.device | None = None,
) -> CheckpointState:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    rng_state = checkpoint["rng_state"]
    torch.set_rng_state(rng_state["torch"].cpu())
    if "cuda" in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])
    np.random.set_state(rng_state["numpy"])
    raw_state = checkpoint["training_state"]
    return CheckpointState(
        training_state=TrainingState(
            step=int(raw_state["step"]),
            consumed_tokens=int(raw_state["consumed_tokens"]),
        ),
        metadata=dict(checkpoint.get("metadata", {})),
        scheduler_state=dict(checkpoint.get("scheduler_state", {})),
    )


def latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    return checkpoints[-1] if checkpoints else None


def rotate_checkpoints(checkpoint_dir: Path, *, keep_last: int) -> None:
    if keep_last < 0:
        raise ValueError("keep_last must be non-negative")
    if keep_last == 0:
        return
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    for checkpoint in checkpoints[:-keep_last]:
        checkpoint.unlink()


def accumulated_train_step(
    model: GPTLanguageModel,
    optimizer: torch.optim.Optimizer,
    micro_batches: tuple[Batch, ...],
    *,
    max_grad_norm: float,
    mixed_precision: str,
    device: torch.device,
) -> StepResult:
    if not micro_batches:
        raise ValueError("micro_batches must not be empty")

    dtype = mixed_precision_dtype(mixed_precision)
    use_amp = dtype is not None and device.type == "cuda"
    autocast_context = torch.autocast(device_type=device.type, dtype=dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for batch in micro_batches:
        inputs = torch.as_tensor(batch.inputs, dtype=torch.long, device=device)
        targets = torch.as_tensor(batch.targets, dtype=torch.long, device=device)
        with autocast_context:
            _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("model did not return a loss")
            scaled_loss = loss / len(micro_batches)
        scaler.scale(scaled_loss).backward()
        total_loss += float(loss.item())

    scaler.unscale_(optimizer)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
    scaler.step(optimizer)
    scaler.update()
    return StepResult(loss=total_loss / len(micro_batches), grad_norm=grad_norm)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    tokens: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    eval_iters: int,
    mixed_precision: str,
    device: torch.device,
    rng: np.random.Generator,
) -> float:
    if eval_iters < 1:
        raise ValueError("eval_iters must be positive")

    dtype = mixed_precision_dtype(mixed_precision)
    use_amp = dtype is not None and device.type == "cuda"
    autocast_context = torch.autocast(device_type=device.type, dtype=dtype) if use_amp else nullcontext()
    was_training = model.training
    model.eval()
    losses: list[float] = []
    for _ in range(eval_iters):
        batch = get_memmap_batch(tokens, batch_size=batch_size, seq_len=seq_len, rng=rng)
        inputs = torch.as_tensor(batch.inputs, dtype=torch.long, device=device)
        targets = torch.as_tensor(batch.targets, dtype=torch.long, device=device)
        with autocast_context:
            _, loss = model(inputs, targets)
            if loss is None:
                raise RuntimeError("model did not return a loss")
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def train_model(config: TrainingConfig) -> TrainingRunResult:
    if config.steps < 1:
        raise ValueError("steps must be positive")
    if config.seq_len < 1:
        raise ValueError("seq_len must be positive")
    if config.micro_batch_size < 1:
        raise ValueError("micro_batch_size must be positive")
    if config.grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be positive")
    if config.checkpoint_interval_steps < 1:
        raise ValueError("checkpoint_interval_steps must be positive")
    if config.checkpoint_keep_last < 0:
        raise ValueError("checkpoint_keep_last must be non-negative")
    if config.eval_interval_steps < 0:
        raise ValueError("eval_interval_steps must be non-negative")
    if config.eval_iters < 1:
        raise ValueError("eval_iters must be positive")

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    eval_rng = np.random.default_rng(config.seed + 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTLanguageModel(config.model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    state = TrainingState(step=0, consumed_tokens=0)
    min_learning_rate = (
        config.min_learning_rate
        if config.min_learning_rate is not None
        else config.learning_rate / 10
    )
    lr_decay_steps = config.lr_decay_steps if config.lr_decay_steps is not None else config.steps
    _ = learning_rate_for_step(
        0,
        learning_rate=config.learning_rate,
        min_learning_rate=min_learning_rate,
        warmup_steps=config.warmup_steps,
        lr_decay_steps=lr_decay_steps,
    )

    if config.resume:
        checkpoint_path = latest_checkpoint(config.checkpoint_dir)
        if checkpoint_path is not None:
            checkpoint = load_checkpoint(checkpoint_path, model=model, optimizer=optimizer, map_location=device)
            state = checkpoint.training_state

    train_tokens = load_token_bin(config.train_bin)
    val_tokens = load_token_bin(config.val_bin) if config.val_bin is not None else None
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    health_config = HealthCheckConfig(max_grad_norm=config.max_grad_norm, min_tokens_per_second=0.0)
    losses: list[float] = []
    val_losses: list[float] = []
    grad_norms: list[float] = []
    health_checks: list[HealthCheckResult] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    start_consumed_tokens = state.consumed_tokens
    final_checkpoint_path = config.checkpoint_dir / f"step_{state.step:06d}.pt"

    for step in range(state.step, config.steps):
        current_lr = learning_rate_for_step(
            step,
            learning_rate=config.learning_rate,
            min_learning_rate=min_learning_rate,
            warmup_steps=config.warmup_steps,
            lr_decay_steps=lr_decay_steps,
        )
        apply_learning_rate(optimizer, current_lr)
        micro_batches = tuple(
            get_memmap_batch(
                train_tokens,
                batch_size=config.micro_batch_size,
                seq_len=config.seq_len,
                rng=rng,
            )
            for _ in range(config.grad_accum_steps)
        )
        result = accumulated_train_step(
            model,
            optimizer,
            micro_batches,
            max_grad_norm=config.max_grad_norm,
            mixed_precision=config.mixed_precision,
            device=device,
        )
        next_step = step + 1
        state = TrainingState(
            step=next_step,
            consumed_tokens=(
                state.consumed_tokens
                + config.micro_batch_size * config.grad_accum_steps * config.seq_len
            ),
        )
        losses.append(result.loss)
        grad_norms.append(result.grad_norm)

        should_checkpoint = (
            next_step == config.steps
            or next_step % config.checkpoint_interval_steps == 0
        )
        if should_checkpoint:
            final_checkpoint_path = config.checkpoint_dir / f"step_{next_step:06d}.pt"
            save_checkpoint(
                final_checkpoint_path,
                model=model,
                optimizer=optimizer,
                training_state=state,
                metadata={
                    "seq_len": config.seq_len,
                    "micro_batch_size": config.micro_batch_size,
                    "grad_accum_steps": config.grad_accum_steps,
                    "mixed_precision": config.mixed_precision,
                },
                scheduler_state={
                    "learning_rate": config.learning_rate,
                    "min_learning_rate": min_learning_rate,
                    "warmup_steps": config.warmup_steps,
                    "lr_decay_steps": lr_decay_steps,
                    "current_lr": current_lr,
                },
            )
            rotate_checkpoints(
                config.checkpoint_dir,
                keep_last=config.checkpoint_keep_last,
            )

        should_eval = (
            val_tokens is not None
            and config.eval_interval_steps > 0
            and (next_step == config.steps or next_step % config.eval_interval_steps == 0)
        )
        if should_eval:
            val_losses.append(
                estimate_loss(
                    model,
                    val_tokens,
                    batch_size=config.micro_batch_size,
                    seq_len=config.seq_len,
                    eval_iters=config.eval_iters,
                    mixed_precision=config.mixed_precision,
                    device=device,
                    rng=eval_rng,
                )
            )

        elapsed = max(time.perf_counter() - started_at, 1e-9)
        tokens_per_second = (state.consumed_tokens - start_consumed_tokens) / elapsed
        checkpoint_ok = (not should_checkpoint) or final_checkpoint_path.exists()
        health_checks.append(
            check_training_health(
                TrainingMetrics(
                    step=state.step,
                    loss=result.loss,
                    grad_norm=result.grad_norm,
                    tokens_per_second=tokens_per_second,
                    checkpoint_saved=checkpoint_ok,
                ),
                health_config,
            )
        )

    elapsed = max(time.perf_counter() - started_at, 1e-9)
    return TrainingRunResult(
        final_checkpoint_path=final_checkpoint_path,
        final_state=state,
        losses=tuple(losses),
        val_losses=tuple(val_losses),
        grad_norms=tuple(grad_norms),
        health_checks=tuple(health_checks),
        tokens_per_second=(state.consumed_tokens - start_consumed_tokens) / elapsed,
        device=str(device),
        peak_memory_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        mixed_precision=config.mixed_precision if device.type == "cuda" else "none",
    )

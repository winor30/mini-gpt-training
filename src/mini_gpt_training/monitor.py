from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrainingMetrics:
    step: int
    loss: float
    grad_norm: float
    tokens_per_second: float
    checkpoint_saved: bool


@dataclass(frozen=True)
class HealthCheckConfig:
    max_grad_norm: float = 1.0
    min_tokens_per_second: float = 0.0


@dataclass(frozen=True)
class HealthCheckResult:
    healthy: bool
    reasons: tuple[str, ...]


def check_training_health(metrics: TrainingMetrics, config: HealthCheckConfig) -> HealthCheckResult:
    if config.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if config.min_tokens_per_second < 0:
        raise ValueError("min_tokens_per_second must be non-negative")

    reasons: list[str] = []
    if not math.isfinite(metrics.loss):
        reasons.append("loss_not_finite")
    if not math.isfinite(metrics.grad_norm) or metrics.grad_norm > config.max_grad_norm:
        reasons.append("grad_norm_too_high")
    if metrics.tokens_per_second < config.min_tokens_per_second:
        reasons.append("throughput_too_low")
    if not metrics.checkpoint_saved:
        reasons.append("checkpoint_not_saved")
    return HealthCheckResult(healthy=not reasons, reasons=tuple(reasons))

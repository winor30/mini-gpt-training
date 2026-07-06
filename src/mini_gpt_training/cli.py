from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from mini_gpt_training.data import prepare_text_dataset
from mini_gpt_training.model import GPT2_SMALL_CONFIG, GPTConfig
from mini_gpt_training.sample import sample_text
from mini_gpt_training.train import TrainingConfig, train_model


@dataclass(frozen=True)
class BenchmarkCase:
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int

    @property
    def label(self) -> str:
        return f"seq{self.seq_len}_mb{self.micro_batch_size}_ga{self.grad_accum_steps}"


def parse_case(raw: str) -> BenchmarkCase:
    parts = raw.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("case must be formatted as seq_len:micro_batch_size:grad_accum_steps")
    try:
        seq_len, micro_batch_size, grad_accum_steps = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("case values must be integers") from exc
    if seq_len < 1 or micro_batch_size < 1 or grad_accum_steps < 1:
        raise argparse.ArgumentTypeError("case values must be positive")
    return BenchmarkCase(seq_len, micro_batch_size, grad_accum_steps)


def model_config_from_preset(preset: str, *, seq_len: int) -> GPTConfig:
    if preset == "gpt2-small":
        return GPT2_SMALL_CONFIG
    if preset == "tiny-test":
        return GPTConfig(
            vocab_size=256,
            context_length=seq_len,
            n_layers=1,
            d_model=32,
            n_heads=4,
            d_ff=64,
        )
    raise ValueError(f"unknown model preset: {preset}")


def prepare_dataset_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoding", default="gpt2")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    dataset = prepare_text_dataset(
        args.input,
        args.output_dir,
        encoding_name=args.encoding,
        val_fraction=args.val_fraction,
    )
    print(
        "dataset_prepared "
        f"train_bin={dataset.train_path} "
        f"val_bin={dataset.val_path} "
        f"meta={dataset.metadata_path} "
        f"tokenizer={dataset.tokenizer_path} "
        f"train_tokens={dataset.metadata.train_token_count} "
        f"val_tokens={dataset.metadata.val_token_count} "
        f"tokenizer_name={dataset.metadata.tokenizer_name}",
    )


def train_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--val-bin", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lr-decay-steps", type=int)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--mixed-precision", choices=("none", "fp16", "bf16"), default="none")
    parser.add_argument("--checkpoint-interval-steps", type=int, default=100)
    parser.add_argument("--checkpoint-keep-last", type=int, default=0)
    parser.add_argument("--eval-interval-steps", type=int, default=0)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-preset", choices=("gpt2-small", "tiny-test"), default="gpt2-small")
    args = parser.parse_args()

    model_config = model_config_from_preset(args.model_preset, seq_len=args.seq_len)
    result = train_model(
        TrainingConfig(
            train_bin=args.train_bin,
            val_bin=args.val_bin,
            checkpoint_dir=args.checkpoint_dir,
            steps=args.steps,
            seq_len=args.seq_len,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_steps=args.warmup_steps,
            lr_decay_steps=args.lr_decay_steps,
            max_grad_norm=args.max_grad_norm,
            mixed_precision=args.mixed_precision,
            checkpoint_interval_steps=args.checkpoint_interval_steps,
            checkpoint_keep_last=args.checkpoint_keep_last,
            eval_interval_steps=args.eval_interval_steps,
            eval_iters=args.eval_iters,
            seed=args.seed,
            resume=args.resume,
            model_config=model_config,
        )
    )
    print_training_summary("train_completed", result)


def benchmark_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/benchmark"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--case", action="append", type=parse_case, required=True)
    parser.add_argument("--mixed-precision", choices=("none", "fp16", "bf16"), default="bf16")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lr-decay-steps", type=int)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-interval-steps", type=int, default=0)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-preset", choices=("gpt2-small", "tiny-test"), default="gpt2-small")
    args = parser.parse_args()

    for index, case in enumerate(args.case):
        result = train_model(
            TrainingConfig(
                train_bin=args.train_bin,
                val_bin=None,
                checkpoint_dir=args.checkpoint_dir / f"case_{index:02d}",
                steps=args.steps,
                seq_len=case.seq_len,
                micro_batch_size=case.micro_batch_size,
                grad_accum_steps=case.grad_accum_steps,
                learning_rate=args.learning_rate,
                min_learning_rate=args.min_learning_rate,
                warmup_steps=args.warmup_steps,
                lr_decay_steps=args.lr_decay_steps,
                max_grad_norm=args.max_grad_norm,
                mixed_precision=args.mixed_precision,
                checkpoint_interval_steps=args.steps,
                eval_interval_steps=args.eval_interval_steps,
                eval_iters=args.eval_iters,
                seed=args.seed,
                model_config=model_config_from_preset(args.model_preset, seq_len=case.seq_len),
            )
        )
        print_training_summary("benchmark_completed", result, case=case.label)


def sample_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encoding", default="gpt2")
    parser.add_argument("--model-preset", choices=("gpt2-small",), default="gpt2-small")
    args = parser.parse_args()

    result = sample_text(
        args.checkpoint,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
        encoding_name=args.encoding,
        model_config=model_config_from_preset(args.model_preset, seq_len=GPT2_SMALL_CONFIG.context_length),
    )
    print(
        json.dumps(
            {
                "event": "sample_completed",
                "checkpoint": str(args.checkpoint),
                "prompt": result.prompt,
                "generated_text": result.generated_text,
                "token_count": len(result.token_ids),
                "device": result.device,
            },
            ensure_ascii=False,
        )
    )


def print_training_summary(prefix: str, result, *, case: str | None = None) -> None:
    case_field = f"case={case} " if case is not None else ""
    val_loss = "none" if result.final_val_loss is None else f"{result.final_val_loss:.6f}"
    print(
        f"{prefix} "
        f"{case_field}"
        f"loss={result.final_loss:.6f} "
        f"val_loss={val_loss} "
        f"grad_norm={result.max_grad_norm:.6f} "
        f"tokens_per_second={result.tokens_per_second:.2f} "
        f"device={result.device} "
        f"peak_memory_bytes={result.peak_memory_bytes} "
        f"checkpoint={result.final_checkpoint_path} "
        f"step={result.final_state.step} "
        f"consumed_tokens={result.final_state.consumed_tokens} "
        f"mixed_precision={result.mixed_precision} "
        f"health_reasons={','.join(result.health_reasons) or 'none'}",
    )

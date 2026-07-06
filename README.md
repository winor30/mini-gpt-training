# mini-gpt-training

Self-contained GPT-2 small style pretraining stack.

## Scope

The v1 target is practical pretraining plumbing for a GPT-2 small style model:

- `vocab_size=50257`
- `context_length=1024`
- `n_layers=12`
- `d_model=768`
- `n_heads=12`
- `d_ff=3072`
- tokenizer: `tiktoken:gpt2`

It includes dataset preparation, memmap batch sampling, training with gradient accumulation, mixed precision, gradient clipping, validation loss checks, checkpoint/resume, basic health checks, benchmark output, and RunPod helper scripts.
It also includes a minimal checkpoint sampling command for verifying that a trained checkpoint can be loaded and used for generation.

## CLI

```sh
mini-gpt-prepare-dataset --input data/input.txt --output-dir data/openwebtext --encoding gpt2 --val-fraction 0.1
mini-gpt-train --train-bin data/openwebtext/train.bin --val-bin data/openwebtext/val.bin --checkpoint-dir checkpoints/gpt2-small --steps 1000 --seq-len 1024 --micro-batch-size 2 --grad-accum-steps 1 --mixed-precision bf16 --eval-interval-steps 100 --eval-iters 20 --resume
mini-gpt-benchmark --train-bin data/openwebtext/train.bin --case 1024:2:1 --steps 100
mini-gpt-sample --checkpoint checkpoints/gpt2-small/step_001000.pt --prompt "Once upon a time" --max-new-tokens 80 --temperature 0.8 --top-k 50
```

Each training and benchmark command prints a one-line machine-readable summary containing training loss, validation loss when enabled, gradient norm, throughput, device, peak memory, and checkpoint path. Sampling prints a JSON object containing the prompt, generated text, token count, and device.

## RunPod

The scripts in `scripts/runpod/` keep cloud orchestration local to this repository. They transfer only a tarball of the repository contents, optionally upload a local `train.bin`, run training or benchmark commands, save logs, and clean up the pod unless `KEEP_POD=1`.

## Verification

```sh
uv run pytest
```

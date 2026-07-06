from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_runpod_up_contains_cleanup_budget_upload_and_tarball_transfer() -> None:
    script = read("scripts/runpod/up.sh")

    assert "trap cleanup EXIT INT TERM" in script
    assert "RUNPOD_TERMINATE_AFTER" in script
    assert "--terminate-after" in script
    assert "archive --format=tar.gz" in script
    assert "mini-gpt-training.tar.gz" in script
    assert "MINI_GPT_LOCAL_TRAIN_BIN" in script
    assert "cat > '${REMOTE_DIR}/${REMOTE_TRAIN_BIN}'" in script
    assert "meta.json" in script
    assert "tokenizer.json" in script
    assert "BENCHMARK_CASES" in script
    assert "benchmark_case_args" in script
    assert "runpodctl pod delete" in script
    assert "runpodctl pod stop" in script
    assert "KEEP_POD" in script
    assert 'tee "${LOG_PATH}"' in script


def test_runpod_up_mentions_a100_h100_defaults() -> None:
    script = read("scripts/runpod/up.sh")

    assert "A100" in script
    assert "H100" in script
    assert "RUNPOD_GPU_ID" in script


def test_runpod_train_uses_network_volume_dataset_and_train_cli() -> None:
    script = read("scripts/runpod/train.sh")

    assert "runpodctl network-volume create" in script
    assert "--network-volume-id" in script
    assert "--volume-mount-path" in script
    assert "git -C" in script
    assert "archive --format=tar.gz" in script
    assert "uv sync --extra hf" in script
    assert "mini-gpt-prepare-hf-dataset" in script
    assert "mini-gpt-train" in script
    assert "--warmup-steps" in script
    assert "--lr-decay-steps" in script
    assert "--checkpoint-keep-last" in script
    assert "--eval-interval-steps" in script
    assert "--eval-iters" in script
    assert "--resume" in script
    assert "trap cleanup EXIT INT TERM" in script

import sys

import numpy as np

from mini_gpt_training.cli import BenchmarkCase, benchmark_main, parse_case


def test_parse_benchmark_case() -> None:
    assert parse_case("1024:2:1") == BenchmarkCase(1024, 2, 1)
    assert parse_case("1024:2:1").label == "seq1024_mb2_ga1"


def test_benchmark_cli_prints_machine_readable_summary(tmp_path, monkeypatch, capsys) -> None:
    train_bin = tmp_path / "train.bin"
    (np.arange(128, dtype=np.uint16) % 128).tofile(train_bin)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mini-gpt-benchmark",
            "--train-bin",
            str(train_bin),
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--steps",
            "1",
            "--case",
            "8:1:1",
            "--model-preset",
            "tiny-test",
            "--mixed-precision",
            "none",
        ],
    )
    benchmark_main()
    captured = capsys.readouterr()

    assert "benchmark_completed case=seq8_mb1_ga1" in captured.out
    assert "loss=" in captured.out
    assert "val_loss=" in captured.out
    assert "grad_norm=" in captured.out
    assert "tokens_per_second=" in captured.out
    assert "device=" in captured.out
    assert "peak_memory_bytes=" in captured.out
    assert "checkpoint=" in captured.out

import json

import numpy as np
import mini_gpt_training.hf_data as hf_data

from mini_gpt_training.data import (
    get_memmap_batch,
    load_token_bin,
    prepare_text_dataset,
)


def test_prepare_dataset_writes_bins_metadata_and_tokenizer(tmp_path) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text("hello world " * 100, encoding="utf-8")

    dataset = prepare_text_dataset(input_path, tmp_path / "dataset", val_fraction=0.2)

    assert dataset.train_path.exists()
    assert dataset.val_path.exists()
    assert dataset.metadata_path.exists()
    assert dataset.tokenizer_path.exists()
    metadata = json.loads(dataset.metadata_path.read_text(encoding="utf-8"))
    tokenizer = json.loads(dataset.tokenizer_path.read_text(encoding="utf-8"))
    assert metadata["tokenizer_name"] == "tiktoken:gpt2"
    assert tokenizer["encoding_name"] == "gpt2"
    assert metadata["train_token_count"] > metadata["val_token_count"]
    assert metadata["dtype"] == "uint16"


def test_memmap_batch_returns_shifted_inputs_and_targets(tmp_path) -> None:
    token_path = tmp_path / "train.bin"
    np.arange(32, dtype=np.uint16).tofile(token_path)
    tokens = load_token_bin(token_path)

    batch = get_memmap_batch(
        tokens,
        batch_size=4,
        seq_len=6,
        rng=np.random.default_rng(0),
    )

    assert batch.inputs.shape == batch.targets.shape == (4, 6)
    np.testing.assert_array_equal(batch.inputs[:, 1:], batch.targets[:, :-1])


def test_load_token_bin_uses_metadata_dtype(tmp_path) -> None:
    token_path = tmp_path / "train.bin"
    np.arange(16, dtype=np.uint16).tofile(token_path)
    (tmp_path / "meta.json").write_text(
        json.dumps(
            {
                "vocab_size": 50257,
                "train_token_count": 16,
                "val_token_count": 0,
                "dtype": "uint16",
                "tokenizer_name": "tiktoken:gpt2",
            }
        ),
        encoding="utf-8",
    )

    tokens = load_token_bin(token_path)

    assert tokens.dtype == np.uint16
    np.testing.assert_array_equal(np.asarray(tokens), np.arange(16, dtype=np.uint16))


def test_prepare_hf_streaming_dataset_writes_uint16_bins(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        hf_data,
        "load_dataset",
        lambda *args, **kwargs: iter(
            [
                {"text": "hello world " * 20},
                {"text": "another document " * 20},
            ]
        ),
    )

    dataset = hf_data.prepare_hf_streaming_text_dataset(
        tmp_path / "hf",
        dataset_name="fake/fineweb",
        dataset_config="sample",
        train_token_count=16,
        val_token_count=8,
    )

    assert dataset.metadata.dtype == "uint16"
    assert load_token_bin(dataset.train_path).dtype == np.uint16
    assert len(load_token_bin(dataset.train_path)) == 16
    assert len(load_token_bin(dataset.val_path)) == 8

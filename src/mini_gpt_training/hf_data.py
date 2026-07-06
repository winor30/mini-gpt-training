from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from datasets import load_dataset
import numpy as np
import tiktoken

from mini_gpt_training.data import (
    METADATA_FILENAME,
    TOKENIZER_FILENAME,
    PreparedDataset,
    TokenDatasetMetadata,
    token_dtype_for_vocab_size,
)


def prepare_hf_streaming_text_dataset(
    output_dir: Path,
    *,
    dataset_name: str,
    dataset_config: str | None = None,
    split: str = "train",
    text_column: str = "text",
    encoding_name: str = "gpt2",
    train_token_count: int,
    val_token_count: int,
    append_eot: bool = True,
) -> PreparedDataset:
    if train_token_count < 1:
        raise ValueError("train_token_count must be positive")
    if val_token_count < 1:
        raise ValueError("val_token_count must be positive")

    encoding = tiktoken.get_encoding(encoding_name)
    token_dtype = token_dtype_for_vocab_size(encoding.n_vocab)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    metadata_path = output_dir / METADATA_FILENAME
    tokenizer_path = output_dir / TOKENIZER_FILENAME

    train_written = 0
    val_written = 0
    stream = load_dataset(
        dataset_name,
        dataset_config,
        split=split,
        streaming=True,
    )

    with train_path.open("wb") as train_file, val_path.open("wb") as val_file:
        for row in stream:
            text = row.get(text_column)
            if not isinstance(text, str) or not text:
                continue
            token_ids = encoding.encode_ordinary(text)
            if append_eot:
                token_ids.append(encoding.eot_token)
            offset = 0
            while offset < len(token_ids) and train_written < train_token_count:
                take = min(len(token_ids) - offset, train_token_count - train_written)
                np.asarray(token_ids[offset : offset + take], dtype=token_dtype).tofile(train_file)
                train_written += take
                offset += take
            while offset < len(token_ids) and val_written < val_token_count:
                take = min(len(token_ids) - offset, val_token_count - val_written)
                np.asarray(token_ids[offset : offset + take], dtype=token_dtype).tofile(val_file)
                val_written += take
                offset += take
            if train_written >= train_token_count and val_written >= val_token_count:
                break

    if train_written < train_token_count or val_written < val_token_count:
        raise ValueError(
            "stream ended before requested token counts were written: "
            f"train={train_written}/{train_token_count} "
            f"val={val_written}/{val_token_count}"
        )

    tokenizer_payload = {
        "type": "tiktoken",
        "encoding_name": encoding_name,
        "vocab_size": encoding.n_vocab,
    }
    tokenizer_path.write_text(json.dumps(tokenizer_payload, indent=2), encoding="utf-8")
    metadata = TokenDatasetMetadata(
        vocab_size=encoding.n_vocab,
        train_token_count=train_written,
        val_token_count=val_written,
        dtype=str(np.dtype(token_dtype)),
        tokenizer_name=f"tiktoken:{encoding_name}",
    )
    metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
    return PreparedDataset(
        train_path=train_path,
        val_path=val_path,
        metadata_path=metadata_path,
        tokenizer_path=tokenizer_path,
        metadata=metadata,
    )

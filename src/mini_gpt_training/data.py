from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tiktoken


TOKEN_DTYPE = np.uint16
METADATA_FILENAME = "meta.json"
TOKENIZER_FILENAME = "tokenizer.json"


@dataclass(frozen=True)
class TokenDatasetMetadata:
    vocab_size: int
    train_token_count: int
    val_token_count: int
    dtype: str
    tokenizer_name: str


@dataclass(frozen=True)
class PreparedDataset:
    train_path: Path
    val_path: Path
    metadata_path: Path
    tokenizer_path: Path
    metadata: TokenDatasetMetadata


@dataclass(frozen=True)
class Batch:
    inputs: np.ndarray
    targets: np.ndarray


def split_train_val_tokens(
    token_ids: np.ndarray,
    *,
    val_fraction: float,
    min_val_tokens: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    if token_ids.ndim != 1:
        raise ValueError("token_ids must be a 1D array")
    if len(token_ids) < 2:
        raise ValueError("token_ids must contain at least 2 values")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    if min_val_tokens < 1:
        raise ValueError("min_val_tokens must be positive")

    val_count = max(min_val_tokens, int(round(len(token_ids) * val_fraction)))
    if val_count >= len(token_ids):
        val_count = len(token_ids) - 1
    return token_ids[:-val_count], token_ids[-val_count:]


def prepare_text_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    encoding_name: str = "gpt2",
    val_fraction: float = 0.1,
) -> PreparedDataset:
    text = input_path.read_text(encoding="utf-8")
    if not text:
        raise ValueError("input text must not be empty")

    encoding = tiktoken.get_encoding(encoding_name)
    token_dtype = token_dtype_for_vocab_size(encoding.n_vocab)
    token_ids = np.asarray(encoding.encode(text), dtype=token_dtype)
    train_tokens, val_tokens = split_train_val_tokens(token_ids, val_fraction=val_fraction)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    metadata_path = output_dir / METADATA_FILENAME
    tokenizer_path = output_dir / TOKENIZER_FILENAME

    train_tokens.astype(token_dtype).tofile(train_path)
    val_tokens.astype(token_dtype).tofile(val_path)

    tokenizer_payload = {
        "type": "tiktoken",
        "encoding_name": encoding_name,
        "vocab_size": encoding.n_vocab,
    }
    tokenizer_path.write_text(json.dumps(tokenizer_payload, indent=2), encoding="utf-8")

    metadata = TokenDatasetMetadata(
        vocab_size=encoding.n_vocab,
        train_token_count=int(len(train_tokens)),
        val_token_count=int(len(val_tokens)),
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


def token_dtype_for_vocab_size(vocab_size: int) -> np.dtype:
    if vocab_size <= np.iinfo(np.uint16).max + 1:
        return np.dtype(np.uint16)
    return np.dtype(np.uint32)


def load_metadata(metadata_path: Path) -> TokenDatasetMetadata:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return TokenDatasetMetadata(
        vocab_size=int(payload["vocab_size"]),
        train_token_count=int(payload["train_token_count"]),
        val_token_count=int(payload["val_token_count"]),
        dtype=str(np.dtype(payload["dtype"])),
        tokenizer_name=str(payload["tokenizer_name"]),
    )


def metadata_path_for_token_bin(path: Path) -> Path:
    return path.parent / METADATA_FILENAME


def dtype_for_token_bin(path: Path) -> np.dtype:
    metadata_path = metadata_path_for_token_bin(path)
    if not metadata_path.exists():
        return np.dtype(TOKEN_DTYPE)
    return np.dtype(load_metadata(metadata_path).dtype)


def load_token_bin(path: Path, *, dtype: np.dtype | None = None) -> np.memmap:
    return np.memmap(path, dtype=dtype or dtype_for_token_bin(path), mode="r")


def get_memmap_batch(
    tokens: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Batch:
    if tokens.ndim != 1:
        raise ValueError("tokens must be a 1D array")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    if len(tokens) < seq_len + 1:
        raise ValueError("tokens must contain at least seq_len + 1 values")

    starts = rng.integers(0, len(tokens) - seq_len, size=batch_size)
    inputs = np.stack([tokens[start : start + seq_len] for start in starts], axis=0)
    targets = np.stack([tokens[start + 1 : start + seq_len + 1] for start in starts], axis=0)
    return Batch(
        inputs=inputs.astype(np.int64, copy=False),
        targets=targets.astype(np.int64, copy=False),
    )

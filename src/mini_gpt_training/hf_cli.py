from __future__ import annotations

import argparse
from pathlib import Path

from mini_gpt_training.hf_data import prepare_hf_streaming_text_dataset


def prepare_hf_dataset_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoding", default="gpt2")
    parser.add_argument("--train-token-count", type=int, required=True)
    parser.add_argument("--val-token-count", type=int, required=True)
    parser.add_argument("--no-append-eot", action="store_true")
    args = parser.parse_args()

    dataset = prepare_hf_streaming_text_dataset(
        args.output_dir,
        dataset_name=args.dataset,
        dataset_config=args.config,
        split=args.split,
        text_column=args.text_column,
        encoding_name=args.encoding,
        train_token_count=args.train_token_count,
        val_token_count=args.val_token_count,
        append_eot=not args.no_append_eot,
    )
    print(
        "hf_dataset_prepared "
        f"train_bin={dataset.train_path} "
        f"val_bin={dataset.val_path} "
        f"meta={dataset.metadata_path} "
        f"tokenizer={dataset.tokenizer_path} "
        f"train_tokens={dataset.metadata.train_token_count} "
        f"val_tokens={dataset.metadata.val_token_count} "
        f"tokenizer_name={dataset.metadata.tokenizer_name}",
    )

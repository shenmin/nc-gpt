from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.model import GPTConfig, estimate_num_parameters
from ncgpt.utils import configure_stdout, save_json


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Export an optimizer-free nc_gpt release checkpoint and manifest."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-vocab", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for path in (args.checkpoint, args.tokenizer):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.tokenizer_vocab is not None and not args.tokenizer_vocab.exists():
        raise FileNotFoundError(args.tokenizer_vocab)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model.pt"
    config_path = args.output_dir / "config.json"
    tokenizer_path = args.output_dir / "tokenizer.model"
    tokenizer_vocab_path = args.output_dir / "tokenizer.vocab"
    manifest_path = args.output_dir / "manifest.json"
    managed_paths = [model_path, config_path, tokenizer_path, manifest_path]
    if args.tokenizer_vocab is not None:
        managed_paths.append(tokenizer_vocab_path)
    existing = [path for path in managed_paths if path.exists()]
    if existing and not args.overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"release artifacts already exist: {joined}; pass --overwrite")

    print(f"loading source checkpoint with mmap: {args.checkpoint}", flush=True)
    source = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    required = {"model", "config", "iter_num"}
    missing = sorted(required - source.keys())
    if missing:
        raise KeyError(f"source checkpoint is missing keys: {missing}")

    cfg = source["config"]
    model_cfg = GPTConfig(**cfg["model"])
    num_parameters = estimate_num_parameters(model_cfg)
    state_dict = source["model"]
    dtype_tensors = Counter(str(tensor.dtype) for tensor in state_dict.values())
    iteration = int(source["iter_num"])
    train_cfg = cfg["train"]
    tokens_per_step = (
        int(train_cfg["batch_size"])
        * int(train_cfg["gradient_accumulation_steps"])
        * model_cfg.block_size
    )

    release = {
        "format": "ncgpt.release.v1",
        "model": state_dict,
        "config": cfg,
        "iter_num": iteration,
        "training_tokens": iteration * tokens_per_step,
        "best_val_loss_observed_during_training": source.get("best_val_loss"),
        "source_checkpoint_created_at": source.get("created_at"),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if "optimizer" in release:
        raise AssertionError("release payload unexpectedly contains optimizer state")

    tmp_model_path = model_path.with_suffix(model_path.suffix + ".tmp")
    print(f"writing optimizer-free weights: {model_path}", flush=True)
    try:
        torch.save(release, tmp_model_path)
        os.replace(tmp_model_path, model_path)
    finally:
        if tmp_model_path.exists():
            tmp_model_path.unlink()

    save_json(config_path, cfg)
    shutil.copy2(args.tokenizer, tokenizer_path)
    if args.tokenizer_vocab is not None:
        shutil.copy2(args.tokenizer_vocab, tokenizer_vocab_path)

    print("computing SHA-256 checksums", flush=True)
    artifacts = {
        "model": file_record(model_path),
        "config": file_record(config_path),
        "tokenizer": file_record(tokenizer_path),
    }
    if args.tokenizer_vocab is not None:
        artifacts["tokenizer_vocab"] = file_record(tokenizer_vocab_path)

    manifest = {
        "schema_version": 1,
        "release_name": args.output_dir.name,
        "format": "ncgpt.release.v1",
        "exported_at": release["exported_at"],
        "source_checkpoint": {
            "path": str(args.checkpoint),
            "bytes": args.checkpoint.stat().st_size,
            "sha256": sha256_file(args.checkpoint),
            "iter_num": iteration,
            "created_at": source.get("created_at"),
        },
        "optimizer_included": False,
        "parameters": num_parameters,
        "training_tokens": iteration * tokens_per_step,
        "context_length": model_cfg.block_size,
        "vocab_size": model_cfg.vocab_size,
        "state_dict_tensor_count": len(state_dict),
        "state_dict_tensor_dtypes": dict(dtype_tensors),
        "artifacts": artifacts,
    }
    save_json(manifest_path, manifest)

    print(f"release: {args.output_dir}")
    print(f"model bytes: {model_path.stat().st_size:,}")
    print(f"model sha256: {artifacts['model']['sha256']}")
    print("optimizer included: false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

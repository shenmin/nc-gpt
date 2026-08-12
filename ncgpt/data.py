from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


DTYPE_BY_NAME = {
    "uint16": np.uint16,
    "uint32": np.uint32,
}


@dataclass(frozen=True)
class SplitInfo:
    name: str
    path: Path
    dtype: np.dtype
    tokens: int
    bytes: int


def load_token_manifest(data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing token manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def split_info(data_dir: Path, split: str, manifest: dict[str, Any] | None = None) -> SplitInfo:
    manifest = manifest or load_token_manifest(data_dir)
    split_meta = manifest["splits"][split]
    dtype_name = split_meta.get("dtype", manifest.get("dtype", "uint16"))
    if dtype_name not in DTYPE_BY_NAME:
        raise ValueError(f"unsupported token dtype: {dtype_name}")
    path = Path(split_meta.get("path", data_dir / f"{split}.bin"))
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        fallback = data_dir / f"{split}.bin"
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(f"missing packed token file for split {split}: {path}")
    return SplitInfo(
        name=split,
        path=path,
        dtype=np.dtype(DTYPE_BY_NAME[dtype_name]),
        tokens=int(split_meta["tokens"]),
        bytes=int(split_meta["bytes"]),
    )


class MemmapTokenDataset:
    """Random contiguous blocks over a packed uint token file."""

    def __init__(self, info: SplitInfo, block_size: int):
        self.info = info
        self.block_size = int(block_size)
        self.data = np.memmap(info.path, dtype=info.dtype, mode="r")
        if len(self.data) != info.tokens:
            raise ValueError(
                f"{info.name} token count mismatch: manifest={info.tokens} memmap={len(self.data)}"
            )
        if len(self.data) <= self.block_size + 1:
            raise ValueError(f"{info.name} has too few tokens for block_size={self.block_size}")

    def __len__(self) -> int:
        return int(len(self.data))

    def close(self) -> None:
        mmap = getattr(self.data, "_mmap", None)
        if mmap is not None and not mmap.closed:
            mmap.close()

    def get_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.block_size - 1
        starts = np.random.randint(0, max_start, size=int(batch_size), dtype=np.int64)
        x = np.empty((batch_size, self.block_size), dtype=np.int64)
        y = np.empty((batch_size, self.block_size), dtype=np.int64)
        for row, start in enumerate(starts):
            chunk = self.data[start : start + self.block_size + 1].astype(np.int64, copy=True)
            x[row] = chunk[:-1]
            y[row] = chunk[1:]

        x_t = torch.from_numpy(x)
        y_t = torch.from_numpy(y)
        if device.type == "cuda":
            x_t = x_t.pin_memory().to(device, non_blocking=True)
            y_t = y_t.pin_memory().to(device, non_blocking=True)
        else:
            x_t = x_t.to(device)
            y_t = y_t.to(device)
        return x_t, y_t


class DataModule:
    def __init__(self, data_dir: Path, block_size: int, device: torch.device):
        self.data_dir = Path(data_dir)
        self.block_size = int(block_size)
        self.device = device
        self.manifest = load_token_manifest(self.data_dir)
        self.datasets = {
            split: MemmapTokenDataset(split_info(self.data_dir, split, self.manifest), self.block_size)
            for split in ("train", "val", "test")
            if split in self.manifest.get("splits", {})
        }

    @property
    def vocab_size(self) -> int:
        return int(self.manifest["vocab_size"])

    @property
    def eot_id(self) -> int:
        return int(self.manifest["eot_id"])

    def get_batch(self, split: str, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if split not in self.datasets:
            raise KeyError(f"split not available: {split}")
        return self.datasets[split].get_batch(batch_size, self.device)

    def close(self) -> None:
        for dataset in self.datasets.values():
            dataset.close()

    def __enter__(self) -> "DataModule":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

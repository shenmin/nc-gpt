from __future__ import annotations

import argparse
import gc
import hashlib
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.data import DataModule, MemmapTokenDataset
from ncgpt.model import GPT, GPTConfig
from ncgpt.utils import configure_stdout, dtype_from_name, load_yaml, save_json, set_seed


def fixed_starts(dataset: MemmapTokenDataset, num_windows: int, seed: int) -> np.ndarray:
    max_start = len(dataset.data) - dataset.block_size - 1
    rng = np.random.default_rng(seed)
    return rng.integers(0, max_start, size=num_windows, dtype=np.int64)


def starts_sha256(starts: np.ndarray) -> str:
    return hashlib.sha256(starts.astype("<i8", copy=False).tobytes()).hexdigest()


def batch_at_starts(
    dataset: MemmapTokenDataset,
    starts: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(starts)
    x = np.empty((batch_size, dataset.block_size), dtype=np.int64)
    y = np.empty((batch_size, dataset.block_size), dtype=np.int64)
    for row, start in enumerate(starts):
        chunk = dataset.data[int(start) : int(start) + dataset.block_size + 1].astype(
            np.int64, copy=True
        )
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


def summarize(losses: np.ndarray, block_size: int, elapsed_seconds: float) -> dict[str, Any]:
    mean = float(losses.mean())
    std = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
    standard_error = std / math.sqrt(len(losses)) if len(losses) > 1 else 0.0
    ci_radius = 1.96 * standard_error
    tokens = int(len(losses) * block_size)
    return {
        "windows": int(len(losses)),
        "tokens": tokens,
        "mean_loss": mean,
        "perplexity": math.exp(mean),
        "window_loss_std": std,
        "standard_error": standard_error,
        "ci95_low": mean - ci_radius,
        "ci95_high": mean + ci_radius,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": tokens / max(elapsed_seconds, 1e-9),
        "window_losses": losses.tolist(),
    }


def summarize_paired_difference(
    left_name: str,
    left_losses: np.ndarray,
    right_name: str,
    right_losses: np.ndarray,
) -> dict[str, Any]:
    differences = left_losses - right_losses
    mean = float(differences.mean())
    std = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
    standard_error = std / math.sqrt(len(differences)) if len(differences) > 1 else 0.0
    ci_radius = 1.96 * standard_error
    return {
        "definition": f"{left_name} loss minus {right_name} loss",
        "mean_difference": mean,
        "standard_error": standard_error,
        "ci95_low": mean - ci_radius,
        "ci95_high": mean + ci_radius,
        "fraction_left_lower": float(np.mean(differences < 0.0)),
    }


def load_model(
    checkpoint_path: Path,
    model_cfg: GPTConfig,
    device: torch.device,
    param_dtype: torch.dtype,
) -> tuple[GPT, dict[str, Any]]:
    started = time.perf_counter()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    model = GPT(model_cfg).to(device=device, dtype=param_dtype)
    model.load_state_dict(checkpoint["model"], strict=True)
    metadata = {
        "path": str(checkpoint_path),
        "iter_num": int(checkpoint["iter_num"]),
        "recorded_best_val_loss": float(checkpoint.get("best_val_loss", float("nan"))),
        "created_at": checkpoint.get("created_at"),
    }
    del checkpoint
    gc.collect()
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
        metadata["load_seconds"] = time.perf_counter() - started
        metadata["allocated_bytes_after_load"] = torch.cuda.memory_allocated(device)
    else:
        metadata["load_seconds"] = time.perf_counter() - started
    return model, metadata


@torch.inference_mode()
def evaluate_model(
    model: GPT,
    dataset: MemmapTokenDataset,
    starts: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    losses: list[np.ndarray] = []
    started = time.perf_counter()
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = batch_at_starts(dataset, batch_starts, device)
        logits, _ = model(x)
        token_losses = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view(len(batch_starts), dataset.block_size)
        losses.append(token_losses.mean(dim=1).cpu().numpy())
        completed = min(offset + len(batch_starts), len(starts))
        if completed % 100 == 0 or completed == len(starts):
            print(f"  evaluated {completed}/{len(starts)} windows", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    loss_array = np.concatenate(losses).astype(np.float64, copy=False)
    return summarize(loss_array, dataset.block_size, elapsed), loss_array


def release_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Compare checkpoints on identical validation windows and test the winner."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    parser.add_argument("--validation-windows", type=int, default=1000)
    parser.add_argument("--test-windows", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("reports/pretrain_final_eval.json"))
    args = parser.parse_args()

    if args.validation_windows <= 0 or args.test_windows <= 0 or args.batch_size <= 0:
        parser.error("window counts and batch size must be positive")
    if args.checkpoints[0].stem == args.checkpoints[1].stem:
        parser.error("checkpoint filenames must have distinct stems")

    cfg = load_yaml(args.config)
    model_cfg = GPTConfig(**cfg["model"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    param_dtype = dtype_from_name(cfg["train"].get("param_dtype", cfg["train"].get("dtype", "float32")))
    torch.set_float32_matmul_precision(cfg["train"].get("matmul_precision", "high"))
    set_seed(args.seed)

    data = DataModule(Path(cfg["data"]["data_dir"]), model_cfg.block_size, device)
    val_starts = fixed_starts(data.datasets["val"], args.validation_windows, args.seed)
    test_starts = fixed_starts(data.datasets["test"], args.test_windows, args.seed + 1)

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": str(args.config),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "parameter_dtype": str(param_dtype),
        "block_size": model_cfg.block_size,
        "batch_size": args.batch_size,
        "validation": {
            "split": "val",
            "seed": args.seed,
            "windows": args.validation_windows,
            "tokens": args.validation_windows * model_cfg.block_size,
            "starts_sha256": starts_sha256(val_starts),
            "start_positions": val_starts.tolist(),
        },
        "test": {
            "split": "test",
            "seed": args.seed + 1,
            "windows": args.test_windows,
            "tokens": args.test_windows * model_cfg.block_size,
            "starts_sha256": starts_sha256(test_starts),
            "start_positions": test_starts.tolist(),
        },
        "checkpoints": {},
    }

    validation_losses: dict[str, np.ndarray] = {}
    checkpoint_paths: dict[str, Path] = {}
    for checkpoint_path in args.checkpoints:
        name = checkpoint_path.stem
        checkpoint_paths[name] = checkpoint_path
        print(f"loading {name}: {checkpoint_path}", flush=True)
        model, metadata = load_model(checkpoint_path, model_cfg, device, param_dtype)
        print(f"evaluating {name} on fixed validation windows", flush=True)
        metrics, losses = evaluate_model(
            model, data.datasets["val"], val_starts, args.batch_size, device
        )
        metadata["validation"] = metrics
        report["checkpoints"][name] = metadata
        validation_losses[name] = losses
        del model
        release_device_cache(device)

    names = [path.stem for path in args.checkpoints]
    selected_name = min(names, key=lambda name: report["checkpoints"][name]["validation"]["mean_loss"])
    report["selection"] = {
        "metric": "lowest mean loss on identical fixed validation windows",
        "selected": selected_name,
        "selected_path": str(checkpoint_paths[selected_name]),
        "paired_difference": summarize_paired_difference(
            names[0], validation_losses[names[0]], names[1], validation_losses[names[1]]
        ),
    }

    print(f"selected {selected_name}; loading it for held-out test evaluation", flush=True)
    model, test_metadata = load_model(checkpoint_paths[selected_name], model_cfg, device, param_dtype)
    test_metrics, _ = evaluate_model(
        model, data.datasets["test"], test_starts, args.batch_size, device
    )
    del model
    release_device_cache(device)
    report["selection"]["test_checkpoint_metadata"] = test_metadata
    report["selection"]["test_metrics"] = test_metrics

    save_json(args.output, report)
    print(f"selected checkpoint: {checkpoint_paths[selected_name]}")
    for name in names:
        metrics = report["checkpoints"][name]["validation"]
        print(
            f"{name} val loss={metrics['mean_loss']:.6f} "
            f"ppl={metrics['perplexity']:.3f} "
            f"95% CI=[{metrics['ci95_low']:.6f}, {metrics['ci95_high']:.6f}]"
        )
    print(
        f"{selected_name} test loss={test_metrics['mean_loss']:.6f} "
        f"ppl={test_metrics['perplexity']:.3f} "
        f"95% CI=[{test_metrics['ci95_low']:.6f}, {test_metrics['ci95_high']:.6f}]"
    )
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

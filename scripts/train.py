from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.data import DataModule
from ncgpt.model import GPT, GPTConfig, estimate_num_parameters
from ncgpt.tokenizer import SentencePieceTokenizer
from ncgpt.utils import (
    configure_optimizer,
    configure_stdout,
    dtype_from_name,
    format_count,
    get_lr,
    load_yaml,
    restore_rng,
    save_checkpoint,
    save_json,
    set_seed,
)


MODEL_STRUCTURE_FIELDS = (
    "vocab_size",
    "block_size",
    "n_layer",
    "n_head",
    "n_embd",
    "bias",
)


def build_config(path: Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_training_schedule(
    train_cfg: dict[str, Any],
    data_manifest: dict[str, Any],
    block_size: int,
) -> dict[str, Any]:
    tokens_per_step = (
        int(train_cfg["batch_size"])
        * int(train_cfg["gradient_accumulation_steps"])
        * int(block_size)
    )
    if tokens_per_step <= 0:
        raise ValueError("tokens per optimizer step must be positive")
    try:
        train_tokens = int(data_manifest["splits"]["train"]["tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("token manifest must contain splits.train.tokens") from exc
    if train_tokens <= block_size + 1:
        raise ValueError(
            f"train split has too few tokens ({train_tokens}) for block_size={block_size}"
        )

    configured_max_iters = train_cfg.get("max_iters")
    max_epochs = train_cfg.get("max_epochs")
    if configured_max_iters is None:
        if max_epochs is None or float(max_epochs) <= 0:
            raise ValueError("set a positive train.max_iters or train.max_epochs")
        max_iters = max(1, math.ceil(train_tokens * float(max_epochs) / tokens_per_step))
        schedule_mode = "max_epochs"
    else:
        max_iters = int(configured_max_iters)
        if max_iters <= 0:
            raise ValueError("train.max_iters must be positive")
        schedule_mode = "max_iters"

    configured_warmup = train_cfg.get("warmup_iters")
    if configured_warmup is None:
        warmup_ratio = float(train_cfg.get("warmup_ratio", 0.0))
        if not 0.0 <= warmup_ratio < 1.0:
            raise ValueError("train.warmup_ratio must be in [0, 1)")
        warmup_iters = min(max_iters - 1, math.ceil(max_iters * warmup_ratio))
    else:
        warmup_iters = int(configured_warmup)
    if warmup_iters < 0 or warmup_iters > max_iters:
        raise ValueError("train.warmup_iters must be in [0, max_iters]")

    configured_decay = train_cfg.get("lr_decay_iters")
    lr_decay_iters = max_iters if configured_decay is None else int(configured_decay)
    if lr_decay_iters < warmup_iters:
        raise ValueError("train.lr_decay_iters must be >= train.warmup_iters")

    train_cfg["max_iters"] = max_iters
    train_cfg["warmup_iters"] = warmup_iters
    train_cfg["lr_decay_iters"] = lr_decay_iters
    effective_epochs = max_iters * tokens_per_step / train_tokens
    return {
        "mode": schedule_mode,
        "train_tokens": train_tokens,
        "tokens_per_step": tokens_per_step,
        "requested_max_epochs": None if max_epochs is None else float(max_epochs),
        "resolved_max_iters": max_iters,
        "resolved_warmup_iters": warmup_iters,
        "resolved_lr_decay_iters": lr_decay_iters,
        "effective_epochs": effective_epochs,
    }


def load_initial_weights(
    init_path: Path,
    model: GPT,
    expected_model_config: dict[str, Any],
) -> dict[str, Any]:
    if not init_path.exists():
        raise FileNotFoundError(f"initial weights not found: {init_path}")
    checkpoint = torch.load(
        init_path,
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"initial weights must contain a checkpoint mapping: {init_path}")
    if "model" not in checkpoint or "config" not in checkpoint:
        raise KeyError("initial weights must contain model and config")
    source_cfg = checkpoint["config"]
    if not isinstance(source_cfg, dict) or not isinstance(source_cfg.get("model"), dict):
        raise ValueError("initial checkpoint config.model is missing or invalid")
    source_model_cfg = source_cfg["model"]
    mismatches = {
        field: {"source": source_model_cfg.get(field), "target": expected_model_config.get(field)}
        for field in MODEL_STRUCTURE_FIELDS
        if source_model_cfg.get(field) != expected_model_config.get(field)
    }
    if mismatches:
        details = ", ".join(
            f"{field}: source={values['source']!r} target={values['target']!r}"
            for field, values in mismatches.items()
        )
        raise ValueError(f"initial checkpoint model structure mismatch ({details})")
    model.load_state_dict(checkpoint["model"], strict=True)
    return {
        "path": str(init_path),
        "format": checkpoint.get("format", "ncgpt.training_checkpoint"),
        "source_iter_num": int(checkpoint.get("iter_num", 0)),
        "source_created_at": checkpoint.get(
            "source_checkpoint_created_at", checkpoint.get("created_at")
        ),
        "optimizer_loaded": False,
    }


def write_training_state(
    out_dir: Path,
    cfg: dict[str, Any],
    model_cfg: GPTConfig,
    iter_num: int,
    best_val_loss: float,
    run_started_at: str,
    run_started_time: float,
    status: str,
) -> None:
    train_cfg = cfg["train"]
    tokens_per_step = int(train_cfg["batch_size"]) * int(train_cfg["gradient_accumulation_steps"]) * model_cfg.block_size
    best_val_loss_value = None if math.isinf(best_val_loss) else best_val_loss
    save_json(
        out_dir / "training_state.json",
        {
            "run_name": cfg.get("run_name"),
            "status": status,
            "started_at": run_started_at,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_seconds_this_run": round(time.time() - run_started_time, 3),
            "iter_num": iter_num,
            "max_iters": int(train_cfg["max_iters"]),
            "tokens_per_step": tokens_per_step,
            "tokens_seen_estimate": iter_num * tokens_per_step,
            "best_val_loss": best_val_loss_value,
            "config": cfg.get("_config_path"),
        },
    )


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: DataModule,
    batch_size: int,
    eval_iters: int,
    amp_dtype: torch.dtype,
    device_type: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split in ("train", "val"):
        if split not in data.datasets:
            continue
        losses = torch.empty(eval_iters)
        for idx in range(eval_iters):
            xb, yb = data.get_batch(split, batch_size)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=device_type == "cuda"):
                _, loss = model(xb, yb)
            losses[idx] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


@torch.no_grad()
def sample_text(
    model: GPT,
    tokenizer: SentencePieceTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
) -> str:
    was_training = model.training
    model.eval()
    try:
        ids = tokenizer.encode(prompt) or [tokenizer.eot_id]
        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
        # A diagnostic sample after a save must not advance the next update's RNG.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
        return tokenizer.decode(out[0].tolist())
    finally:
        model.train(was_training)


def maybe_resume(
    resume_path: Path | None,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float]:
    if resume_path is None:
        return 0, float("inf")
    if not resume_path.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
    if "optimizer" not in checkpoint:
        raise KeyError(
            f"resume checkpoint has no optimizer state: {resume_path}; "
            "use --init-from to start a new training run from model weights"
        )
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "rng" in checkpoint:
        restore_rng(checkpoint["rng"], device)
    return int(checkpoint["iter_num"]), float(checkpoint.get("best_val_loss", float("inf")))


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Train an nc-GPT decoder-only model from mmap token files."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    args = parser.parse_args()
    if args.resume is not None and args.init_from is not None:
        parser.error("--resume and --init-from are mutually exclusive")

    cfg = build_config(args.config)
    train_cfg = cfg["train"]
    set_seed(int(train_cfg.get("seed", 20260701)))

    device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requested CUDA, but torch.cuda.is_available() is false")
    device_type = device.type
    torch.set_float32_matmul_precision(train_cfg.get("matmul_precision", "high"))

    data_cfg = cfg["data"]
    model_cfg = GPTConfig(**cfg["model"])
    data = DataModule(Path(data_cfg["data_dir"]), model_cfg.block_size, device)
    if model_cfg.vocab_size != data.vocab_size:
        raise ValueError(f"model vocab_size={model_cfg.vocab_size}, data vocab_size={data.vocab_size}")
    schedule = resolve_training_schedule(train_cfg, data.manifest, model_cfg.block_size)
    cfg["_resolved_schedule"] = schedule

    tokenizer = SentencePieceTokenizer(Path(data_cfg["tokenizer_path"]))
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(f"tokenizer vocab_size={tokenizer.vocab_size}, model vocab_size={model_cfg.vocab_size}")

    model = GPT(model_cfg)
    param_dtype = dtype_from_name(train_cfg.get("param_dtype", train_cfg.get("dtype", "float32")))
    amp_dtype = dtype_from_name(train_cfg.get("dtype", "bfloat16"))
    if device.type == "cuda":
        model = model.to(device=device, dtype=param_dtype)
    else:
        model = model.to(device=device)

    out_dir = Path(train_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.resume
    if resume_path is None and args.init_from is None and bool(train_cfg.get("resume", False)):
        latest = out_dir / "latest.pt"
        resume_path = latest if latest.exists() else None
    init_path = args.init_from
    if resume_path is None and init_path is None and train_cfg.get("init_from"):
        init_path = Path(train_cfg["init_from"])

    initialization = None
    if init_path is not None:
        initialization = load_initial_weights(init_path, model, cfg["model"])
        print(
            f"initialized model weights from {init_path} "
            f"(source_iter={initialization['source_iter_num']}); optimizer reset"
        )

    if bool(train_cfg.get("compile", False)):
        model = torch.compile(model)

    num_params = estimate_num_parameters(model_cfg)
    print(f"model parameters: {num_params:,} ({format_count(num_params)})")
    print(f"device: {device}, param_dtype: {param_dtype}, amp_dtype: {amp_dtype}")
    print(
        f"batch: micro={train_cfg['batch_size']} grad_accum={train_cfg['gradient_accumulation_steps']} "
        f"tokens/update={train_cfg['batch_size'] * train_cfg['gradient_accumulation_steps'] * model_cfg.block_size:,}"
    )
    print(
        f"schedule: mode={schedule['mode']} max_iters={schedule['resolved_max_iters']:,} "
        f"effective_epochs={schedule['effective_epochs']:.4f}"
    )

    optimizer = configure_optimizer(
        model,
        weight_decay=float(train_cfg["weight_decay"]),
        learning_rate=float(train_cfg["learning_rate"]),
        betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
        device_type=device_type,
        fused=bool(train_cfg.get("fused_adamw", True)),
    )

    save_json(out_dir / "resolved_config.json", cfg)
    if initialization is not None:
        save_json(out_dir / "initialization.json", initialization)
    run_started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    run_started_time = time.time()

    iter_num, best_val_loss = maybe_resume(resume_path, model, optimizer, device)
    if resume_path:
        print(f"resumed from {resume_path} at iter {iter_num}")
    write_training_state(out_dir, cfg, model_cfg, iter_num, best_val_loss, run_started_at, run_started_time, "running")

    scaler = torch.amp.GradScaler("cuda", enabled=device_type == "cuda" and amp_dtype == torch.float16)
    batch_size = int(train_cfg["batch_size"])
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    max_iters = int(train_cfg["max_iters"])
    log_interval = int(train_cfg["log_interval"])
    eval_interval = int(train_cfg["eval_interval"])
    save_interval = int(train_cfg["save_interval"])
    sample_interval = int(train_cfg.get("sample_interval", 0))
    eval_iters = int(train_cfg["eval_iters"])
    grad_clip = float(train_cfg.get("grad_clip", 0.0))

    model.train()
    t0 = time.time()
    last_log_time = t0
    running_loss = 0.0
    running_steps = 0
    while iter_num < max_iters:
        lr = get_lr(
            iter_num,
            learning_rate=float(train_cfg["learning_rate"]),
            min_lr=float(train_cfg["min_lr"]),
            warmup_iters=int(train_cfg["warmup_iters"]),
            lr_decay_iters=int(train_cfg["lr_decay_iters"]),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = data.get_batch("train", batch_size)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=device_type == "cuda"):
                _, loss = model(xb, yb)
                loss = loss / grad_accum
            step_loss += float(loss.item())
            scaler.scale(loss).backward()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        iter_num += 1
        running_loss += step_loss
        running_steps += 1

        if device.type == "cuda":
            torch.cuda.synchronize()

        if iter_num % log_interval == 0 or iter_num == 1:
            now = time.time()
            avg_loss = running_loss / max(1, running_steps)
            dt = now - last_log_time
            tokens = batch_size * grad_accum * model_cfg.block_size * running_steps
            print(f"iter {iter_num:07d} loss {avg_loss:.4f} lr {lr:.3e} tok/s {tokens / max(dt, 1e-9):.0f}")
            last_log_time = now
            running_loss = 0.0
            running_steps = 0
            write_training_state(out_dir, cfg, model_cfg, iter_num, best_val_loss, run_started_at, run_started_time, "running")

        should_eval = eval_iters > 0 and (iter_num % eval_interval == 0 or iter_num == max_iters)
        if should_eval:
            losses = estimate_loss(model, data, batch_size, eval_iters, amp_dtype, device_type)
            val_loss = losses.get("val", float("inf"))
            print(f"eval iter {iter_num:07d}: {json.dumps(losses, ensure_ascii=False)}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(out_dir / "best.pt", model, optimizer, cfg, iter_num, best_val_loss)
                print(f"saved best checkpoint: val_loss={best_val_loss:.4f}")

        if save_interval > 0 and (iter_num % save_interval == 0 or iter_num == max_iters):
            save_checkpoint(out_dir / "latest.pt", model, optimizer, cfg, iter_num, best_val_loss)
            print(f"saved checkpoint: {out_dir / 'latest.pt'}")
            write_training_state(out_dir, cfg, model_cfg, iter_num, best_val_loss, run_started_at, run_started_time, "running")

        if sample_interval > 0 and iter_num % sample_interval == 0:
            sample_cfg = cfg.get("sample", {})
            text = sample_text(
                model,
                tokenizer,
                prompt=str(sample_cfg.get("prompt", "")),
                max_new_tokens=int(sample_cfg.get("max_new_tokens", 200)),
                temperature=float(sample_cfg.get("temperature", 0.8)),
                top_k=int(sample_cfg.get("top_k", 200)),
                device=device,
            )
            print("sample:")
            print(text)

    elapsed = time.time() - t0
    write_training_state(out_dir, cfg, model_cfg, iter_num, best_val_loss, run_started_at, run_started_time, "completed")
    data.close()
    print(f"done iter={iter_num} elapsed_seconds={elapsed:.1f} best_val_loss={best_val_loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

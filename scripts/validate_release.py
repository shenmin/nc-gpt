from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.model import GPT, GPTConfig, estimate_num_parameters
from ncgpt.tokenizer import SentencePieceTokenizer
from ncgpt.utils import configure_stdout, dtype_from_name, save_json, set_seed


PROMPTS = [
    {
        "language": "zh",
        "seed": 20260813,
        "text": "在遥远的未来，人类第一次在月球背面发现了一座城市。",
    },
    {
        "language": "en",
        "seed": 20260814,
        "text": "In the distant future, humanity discovered a silent city on the far side of the Moon.",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def generation_checks(language: str, continuation: str, generated_ids: list[int]) -> dict[str, Any]:
    cjk_chars = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", continuation))
    english_words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", continuation))
    unique_token_ratio = len(set(generated_ids)) / max(1, len(generated_ids))
    checks = {
        "nonempty": bool(continuation.strip()),
        "expected_token_count": len(generated_ids) > 0,
        "language_signal": cjk_chars >= 20 if language == "zh" else english_words >= 20,
        "not_fully_collapsed": unique_token_ratio >= 0.10,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "cjk_characters": cjk_chars,
        "english_words": english_words,
        "unique_token_ratio": unique_token_ratio,
    }


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Reload an nc_gpt release and run deterministic bilingual generation checks."
    )
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_path = args.release_dir / "model.pt"
    tokenizer_path = args.release_dir / "tokenizer.model"
    manifest_path = args.release_dir / "manifest.json"
    for path in (model_path, tokenizer_path, manifest_path):
        if not path.exists():
            raise FileNotFoundError(path)
    output_path = args.output or (args.release_dir / "validation.json")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_model_hash = manifest["artifacts"]["model"]["sha256"]
    expected_tokenizer_hash = manifest["artifacts"]["tokenizer"]["sha256"]
    actual_model_hash = sha256_file(model_path)
    actual_tokenizer_hash = sha256_file(tokenizer_path)
    if actual_model_hash != expected_model_hash:
        raise ValueError("model.pt SHA-256 does not match manifest")
    if actual_tokenizer_hash != expected_tokenizer_hash:
        raise ValueError("tokenizer.model SHA-256 does not match manifest")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    load_started = time.perf_counter()
    checkpoint = torch.load(model_path, map_location="cpu", mmap=True, weights_only=False)
    top_level_keys = sorted(checkpoint.keys())
    if "optimizer" in checkpoint:
        raise AssertionError("release checkpoint contains optimizer state")
    if checkpoint.get("format") != "ncgpt.release.v1":
        raise ValueError(f"unsupported release format: {checkpoint.get('format')}")
    iteration = int(checkpoint["iter_num"])

    cfg = checkpoint["config"]
    model_cfg = GPTConfig(**cfg["model"])
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"tokenizer vocab_size={tokenizer.vocab_size}, model vocab_size={model_cfg.vocab_size}"
        )

    param_dtype = dtype_from_name(cfg["train"].get("param_dtype", cfg["train"].get("dtype", "float32")))
    model = GPT(model_cfg).to(device=device, dtype=param_dtype)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    expected_parameters = estimate_num_parameters(model_cfg)
    if actual_parameters != expected_parameters:
        raise AssertionError(
            f"parameter mismatch: actual={actual_parameters}, expected={expected_parameters}"
        )
    del checkpoint
    if device.type == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started

    generations: list[dict[str, Any]] = []
    for prompt in PROMPTS:
        set_seed(int(prompt["seed"]))
        prompt_ids = tokenizer.encode(str(prompt["text"]))
        x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, :]
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                x,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output_ids = output[0].tolist()
        generated_ids = output_ids[len(prompt_ids) :]
        continuation = tokenizer.decode(generated_ids)
        checks = generation_checks(str(prompt["language"]), continuation, generated_ids)
        checks["checks"]["expected_token_count"] = len(generated_ids) == args.max_new_tokens
        checks["passed"] = all(checks["checks"].values())
        generations.append(
            {
                "language": prompt["language"],
                "seed": prompt["seed"],
                "prompt": prompt["text"],
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": len(generated_ids),
                "elapsed_seconds": elapsed,
                "tokens_per_second": len(generated_ids) / max(elapsed, 1e-9),
                "continuation": continuation,
                "full_text": tokenizer.decode(output_ids),
                "validation": checks,
            }
        )
        print(f"[{prompt['language']}] {prompt['text']}{continuation}", flush=True)

    validation_passed = all(item["validation"]["passed"] for item in generations)
    report = {
        "schema_version": 1,
        "validated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "passed" if validation_passed else "failed",
        "release_dir": str(args.release_dir),
        "model_path": str(model_path),
        "optimizer_absent": True,
        "sha256_verified": True,
        "checkpoint_top_level_keys": top_level_keys,
        "iter_num": iteration,
        "parameters": actual_parameters,
        "parameter_dtype": str(param_dtype),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "load_seconds": load_seconds,
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
        },
        "generations": generations,
    }
    if not math.isfinite(load_seconds):
        raise AssertionError("non-finite load duration")
    save_json(output_path, report)
    print(f"validation status: {report['status']}")
    print(f"report: {output_path}")
    return 0 if validation_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())

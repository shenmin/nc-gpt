from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.model import GPTConfig, estimate_memory_bytes, estimate_num_parameters
from ncgpt.utils import configure_stdout, dtype_from_name, format_bytes, format_count, load_yaml


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(description="Inspect a GPT config without allocating model weights.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    model_cfg = GPTConfig(**cfg["model"])
    param_dtype = dtype_from_name(cfg["train"].get("param_dtype", cfg["train"].get("dtype", "float32")))
    num_params = estimate_num_parameters(model_cfg)
    memory = estimate_memory_bytes(num_params, param_dtype)
    print(f"config: {args.config}")
    print(f"parameters: {num_params:,} ({format_count(num_params)})")
    print(f"block_size: {model_cfg.block_size}")
    print(f"layers: {model_cfg.n_layer}, heads: {model_cfg.n_head}, n_embd: {model_cfg.n_embd}")
    print(f"param dtype: {param_dtype}")
    print("persistent memory estimate, excluding activations/workspace:")
    for key, value in memory.items():
        print(f"  {key}: {format_bytes(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

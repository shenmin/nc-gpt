from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import islice
from pathlib import Path

os.environ.setdefault("HF_HOME", str((Path.cwd() / ".hf_cache").resolve()))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from datasets import get_dataset_config_names, load_dataset


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Inspect Hugging Face dataset configs and sample rows.")
    parser.add_argument("dataset")
    parser.add_argument("--config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    try:
        configs = get_dataset_config_names(args.dataset)
        print("configs:", configs[:30], "..." if len(configs) > 30 else "")
    except Exception as exc:
        print("configs: unavailable:", exc)

    kwargs = {
        "path": args.dataset,
        "split": args.split,
        "streaming": True,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.config:
        kwargs["name"] = args.config
    ds = load_dataset(**kwargs)
    for row in islice(ds, args.rows):
        preview = {}
        for key, value in row.items():
            if isinstance(value, str):
                preview[key] = value[:500]
            else:
                preview[key] = value
        print(json.dumps(preview, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.model import GPT, GPTConfig
from ncgpt.tokenizer import SentencePieceTokenizer
from ncgpt.utils import configure_stdout, dtype_from_name, set_seed


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(description="Generate text from an nc_gpt checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = checkpoint["config"]
    sibling_tokenizer = args.checkpoint.parent / "tokenizer.model"
    tokenizer_path = args.tokenizer
    if tokenizer_path is None:
        tokenizer_path = sibling_tokenizer if sibling_tokenizer.exists() else Path(cfg["data"]["tokenizer_path"])
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    model_cfg = GPTConfig(**cfg["model"])
    model = GPT(model_cfg)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    device = torch.device(args.device)
    param_dtype = dtype_from_name(cfg["train"].get("param_dtype", cfg["train"].get("dtype", "float32")))
    if device.type == "cuda":
        model = model.to(device=device, dtype=param_dtype)
    else:
        model = model.to(device=device)
    model.eval()
    set_seed(args.seed)

    prompt = args.prompt or cfg.get("sample", {}).get("prompt", "")
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.eot_id]
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
    with torch.inference_mode():
        out = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    print(tokenizer.decode(out[0].tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

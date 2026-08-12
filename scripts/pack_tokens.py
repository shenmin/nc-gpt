from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import yaml
import zstandard as zstd


def iter_jsonl_zst(path: Path):
    with path.open("rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text:
            if line.strip():
                yield json.loads(line)


def dtype_from_name(name: str):
    if name == "uint16":
        return np.uint16
    if name == "uint32":
        return np.uint32
    raise ValueError(f"unsupported dtype: {name}")


def pack_split(
    split: str,
    corpus_dir: Path,
    output_dir: Path,
    sp: spm.SentencePieceProcessor,
    eot_id: int,
    dtype_name: str,
) -> dict[str, Any]:
    dtype = dtype_from_name(dtype_name)
    if dtype == np.uint16 and sp.vocab_size() > 65536:
        raise ValueError("uint16 output requires tokenizer vocab_size <= 65536")

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_dir / f"{split}.bin.tmp"
    final_path = output_dir / f"{split}.bin"
    meta_path = output_dir / f"{split}.meta.json"
    source_stats: dict[str, dict[str, int]] = {}
    total_docs = 0
    total_tokens = 0
    start = time.time()

    if tmp_path.exists():
        tmp_path.unlink()

    with tmp_path.open("wb") as out:
        for path in sorted((corpus_dir / split).glob("*.jsonl.zst")):
            source = path.name.replace(".jsonl.zst", "")
            docs = 0
            tokens = 0
            print(f"[pack:{split}] source={source} path={path}", flush=True)
            for row in iter_jsonl_zst(path):
                text = row.get("text", "")
                if not isinstance(text, str) or not text:
                    continue
                ids = sp.encode(text, out_type=int)
                ids.append(eot_id)
                arr = np.asarray(ids, dtype=dtype)
                out.write(arr.tobytes())
                docs += 1
                tokens += len(ids)
                total_docs += 1
                total_tokens += len(ids)
                if docs % 100000 == 0:
                    out.flush()
                    os.fsync(out.fileno())
                    print(
                        f"[pack:{split}] {source} docs={docs} "
                        f"tokens={tokens} total_tokens={total_tokens} "
                        f"elapsed={time.time() - start:.0f}s",
                        flush=True,
                    )
            source_stats[source] = {"docs": docs, "tokens": tokens}
            out.flush()
            os.fsync(out.fileno())

    if final_path.exists():
        final_path.unlink()
    tmp_path.rename(final_path)
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": split,
        "path": str(final_path),
        "dtype": dtype_name,
        "bytes": final_path.stat().st_size,
        "docs": total_docs,
        "tokens": total_tokens,
        "vocab_size": sp.vocab_size(),
        "eot_id": eot_id,
        "sources": source_stats,
        "elapsed_seconds": round(time.time() - start, 3),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pack:{split}] done docs={total_docs} tokens={total_tokens} bytes={meta['bytes']}")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack JSONL.zst corpus text into contiguous token binary files.")
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--splits", nargs="*", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tok_cfg = cfg["tokenizer"]
    packing_cfg = cfg["packing"]
    model_path = args.tokenizer or (Path(cfg["output_dir"]) / f"{tok_cfg['model_prefix']}.model")
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    eot = tok_cfg["special_eot"]
    eot_id = sp.piece_to_id(eot)
    if eot_id < 0:
        raise ValueError(f"tokenizer does not contain {eot}")

    output_dir = Path(packing_cfg["output_dir"])
    splits = args.splits or packing_cfg["splits"]
    all_meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tokenizer": str(model_path),
        "vocab_size": sp.vocab_size(),
        "special_eot": eot,
        "eot_id": eot_id,
        "dtype": packing_cfg["dtype"],
        "splits": {},
    }
    for split in splits:
        all_meta["splits"][split] = pack_split(
            split=split,
            corpus_dir=Path(cfg["corpus_dir"]),
            output_dir=output_dir,
            sp=sp,
            eot_id=eot_id,
            dtype_name=packing_cfg["dtype"],
        )
    total_tokens = sum(item["tokens"] for item in all_meta["splits"].values())
    all_meta["total_tokens"] = total_tokens
    all_meta["total_bytes"] = sum(item["bytes"] for item in all_meta["splits"].values())
    (output_dir / "manifest.json").write_text(json.dumps(all_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pack] all done total_tokens={total_tokens} total_bytes={all_meta['total_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

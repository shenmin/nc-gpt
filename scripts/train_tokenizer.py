from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import sentencepiece as spm
import yaml
import zstandard as zstd


SPACE_RE = re.compile(r"\s+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_for_tokenizer(text: str, max_chars: int) -> str:
    text = CONTROL_RE.sub("", text)
    text = SPACE_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip() or text[:max_chars]
    return text


def iter_jsonl_zst(path: Path):
    with path.open("rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text:
            if line.strip():
                yield json.loads(line)


def build_sample(cfg: dict[str, Any], force: bool = False) -> Path:
    sample_cfg = cfg["sample"]
    corpus_dir = Path(cfg["corpus_dir"])
    sample_path = Path(cfg["sample_path"])
    if sample_path.exists() and not force:
        print(f"[sample] exists: {sample_path}")
        return sample_path

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    split = sample_cfg["split"]
    min_chars = int(sample_cfg["min_chars"])
    max_chars = int(sample_cfg["max_chars"])
    max_total_bytes = int(sample_cfg["max_total_bytes"])
    source_limits = {k: int(v) for k, v in sample_cfg["source_bytes"].items()}
    rng = random.Random(int(cfg["seed"]))

    total_bytes = 0
    total_docs = 0
    source_stats: dict[str, dict[str, int]] = {}
    start = time.time()

    with sample_path.open("w", encoding="utf-8", newline="\n") as out:
        for source, source_limit in source_limits.items():
            path = corpus_dir / split / f"{source}.jsonl.zst"
            if not path.exists():
                print(f"[warn] missing source file: {path}", file=sys.stderr)
                continue
            written_bytes = 0
            written_docs = 0
            seen_docs = 0
            print(f"[sample] {source} limit={source_limit} path={path}", flush=True)
            for row in iter_jsonl_zst(path):
                seen_docs += 1
                text = clean_for_tokenizer(str(row.get("text", "")), max_chars=max_chars)
                if len(text) < min_chars:
                    continue
                if rng.random() < 0.02:
                    # Keep a little stochasticity so early sorted documents do not dominate.
                    pass
                encoded = (text + "\n").encode("utf-8")
                if written_bytes + len(encoded) > source_limit or total_bytes + len(encoded) > max_total_bytes:
                    break
                out.write(text)
                out.write("\n")
                written_bytes += len(encoded)
                total_bytes += len(encoded)
                written_docs += 1
                total_docs += 1
                if written_docs % 50000 == 0:
                    print(
                        f"[sample] {source} docs={written_docs} "
                        f"mb={written_bytes / 1_000_000:.1f} total_mb={total_bytes / 1_000_000:.1f}",
                        flush=True,
                    )
            source_stats[source] = {
                "seen_docs": seen_docs,
                "written_docs": written_docs,
                "written_bytes": written_bytes,
            }
            if total_bytes >= max_total_bytes:
                break

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sample_path": str(sample_path),
        "total_docs": total_docs,
        "total_bytes": total_bytes,
        "sources": source_stats,
    }
    manifest_path = sample_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sample] done docs={total_docs} bytes={total_bytes} elapsed={time.time() - start:.1f}s")
    return sample_path


def train_sentencepiece(cfg: dict[str, Any], sample_path: Path, force: bool = False) -> Path:
    tok_cfg = cfg["tokenizer"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = output_dir / tok_cfg["model_prefix"]
    model_path = model_prefix.with_suffix(".model")
    if model_path.exists() and not force:
        print(f"[tokenizer] exists: {model_path}")
        return model_path

    args = {
        "input": str(sample_path),
        "model_prefix": str(model_prefix),
        "vocab_size": int(tok_cfg["vocab_size"]),
        "model_type": tok_cfg["model_type"],
        "character_coverage": float(tok_cfg["character_coverage"]),
        "input_sentence_size": int(tok_cfg["input_sentence_size"]),
        "shuffle_input_sentence": bool(tok_cfg["shuffle_input_sentence"]),
        "user_defined_symbols": tok_cfg["special_eot"],
        "unk_id": 0,
        "bos_id": -1,
        "eos_id": -1,
        "pad_id": -1,
        "byte_fallback": True,
        "normalization_rule_name": "identity",
        "remove_extra_whitespaces": False,
        "split_digits": True,
        "train_extremely_large_corpus": True,
        "num_threads": max(1, (os.cpu_count() or 4) - 1),
    }
    print(f"[tokenizer] training {model_path}", flush=True)
    spm.SentencePieceTrainer.Train(**args)

    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    eot_id = sp.piece_to_id(tok_cfg["special_eot"])
    meta = {
        "model": str(model_path),
        "vocab_size": sp.vocab_size(),
        "special_eot": tok_cfg["special_eot"],
        "eot_id": eot_id,
        "unk_id": sp.unk_id(),
        "byte_fallback": True,
        "dtype_recommendation": "uint16" if sp.vocab_size() <= 65536 else "uint32",
    }
    model_prefix.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tokenizer] done vocab={sp.vocab_size()} eot_id={eot_id}")
    return model_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample corpus text and train a bilingual SentencePiece tokenizer.")
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer.yaml"))
    parser.add_argument("--force-sample", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sample_path = build_sample(cfg, force=args.force_sample)
    train_sentencepiece(cfg, sample_path, force=args.force_train)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

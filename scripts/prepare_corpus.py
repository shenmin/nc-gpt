from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("HF_HOME", str((Path.cwd() / ".hf_cache").resolve()))
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import yaml
import zstandard as zstd
from datasets import get_dataset_config_names, load_dataset
from tqdm import tqdm
import xxhash


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass
class Counters:
    seen: int = 0
    written: int = 0
    skipped_empty: int = 0
    skipped_short: int = 0
    skipped_long: int = 0
    skipped_quality: int = 0
    skipped_score: int = 0
    skipped_duplicate: int = 0
    bytes_written: int = 0


def deep_get(row: dict[str, Any], field: str | None) -> Any:
    if not field:
        return None
    cur: Any = row
    for part in field.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def first_text(row: dict[str, Any], preferred: str | None) -> str:
    value = deep_get(row, preferred)
    if isinstance(value, str):
        return value
    for field in ("text", "content", "raw_content", "article", "document", "body"):
        value = row.get(field)
        if isinstance(value, str):
            return value
    return ""


def normalize_text(text: str) -> str:
    text = CONTROL_RE.sub("", text)
    text = text.replace("\u3000", " ")
    text = text.replace("\ufeff", "")
    lines: list[str] = []
    previous_blank = False
    for line in text.splitlines():
        line = WHITESPACE_RE.sub(" ", line).strip()
        if not line:
            if not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(line)
        previous_blank = False
    return "\n".join(lines).strip()


def alpha_or_cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    useful = sum(1 for ch in text if ch.isalpha() or CJK_RE.match(ch))
    return useful / max(1, len(text))


def repeated_line_ratio(text: str) -> float:
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 8]
    if len(lines) < 6:
        return 0.0
    counts: dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(lines))


def quality_ok(text: str, cleaning: dict[str, Any]) -> tuple[bool, str | None]:
    length = len(text)
    if not text:
        return False, "empty"
    if length < int(cleaning["min_chars"]):
        return False, "short"
    if length > int(cleaning["max_chars"]):
        return False, "long"
    url_hits = len(URL_RE.findall(text))
    if url_hits / max(1, length / 1000) > float(cleaning["max_url_ratio"]) * 100:
        return False, "quality"
    if repeated_line_ratio(text) > float(cleaning["max_repeated_line_ratio"]):
        return False, "quality"
    if alpha_or_cjk_ratio(text) < float(cleaning["min_alpha_or_cjk_ratio"]):
        return False, "quality"
    return True, None


def stable_doc_hash(text: str) -> str:
    compact = re.sub(r"\s+", " ", text).strip().lower()
    return xxhash.xxh3_128_hexdigest(compact)


def assign_split(doc_hash: str, splits: dict[str, float]) -> str:
    value = int(doc_hash[:16], 16) / float(0xFFFFFFFFFFFFFFFF)
    train_cut = float(splits["train"])
    val_cut = train_cut + float(splits["val"])
    if value < train_cut:
        return "train"
    if value < val_cut:
        return "val"
    return "test"


def open_jsonl_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8")
    if path.suffix == ".zst":
        fh = path.open("wb")
        compressor = zstd.ZstdCompressor(level=6).stream_writer(fh)
        return _ZstdTextWriter(fh, compressor)
    return path.open("w", encoding="utf-8", newline="\n")


class _ZstdTextWriter:
    def __init__(self, raw_fh, compressor):
        self.raw_fh = raw_fh
        self.compressor = compressor

    def write(self, text: str) -> int:
        data = text.encode("utf-8")
        self.compressor.write(data)
        return len(data)

    def flush(self) -> None:
        self.compressor.flush(zstd.FLUSH_BLOCK)
        self.raw_fh.flush()
        os.fsync(self.raw_fh.fileno())

    def close(self) -> None:
        self.compressor.close()
        self.raw_fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def dataset_kwargs(source: dict[str, Any], split: str, streaming: bool) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "path": source["dataset"],
        "split": split,
        "streaming": streaming,
        "trust_remote_code": bool(source.get("trust_remote_code", False)),
    }
    if source.get("config"):
        kwargs["name"] = source["config"]
    if source.get("revision"):
        kwargs["revision"] = source["revision"]
    return kwargs


def resolve_config_if_needed(source: dict[str, Any]) -> dict[str, Any]:
    if source.get("config"):
        return source
    dataset = source["dataset"]
    if dataset in {"openbmb/Ultra-FineWeb"}:
        try:
            configs = get_dataset_config_names(dataset, revision=source.get("revision"))
        except Exception as exc:
            print(f"[warn] Could not list configs for {dataset}: {exc}", file=sys.stderr)
            return source
        lang = source.get("lang")
        preferred = [
            lang,
            f"{lang}_CC-MAIN",
            f"{lang}-CC-MAIN",
            f"{lang}_filtered",
            f"{lang}-filtered",
            "zh",
            "en",
            "default",
        ]
        for candidate in preferred:
            if candidate in configs:
                source = dict(source)
                source["config"] = candidate
                return source
        print(f"[warn] No obvious config for {dataset}; first configs: {configs[:10]}", file=sys.stderr)
    return source


def merged_source(defaults: dict[str, Any], source: dict[str, Any], profile_limits: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    merged.update(source)
    if profile_limits.get("max_docs_per_source") is not None:
        merged["max_docs"] = profile_limits["max_docs_per_source"]
    if profile_limits.get("max_output_bytes_per_source") is not None:
        merged["max_output_bytes"] = profile_limits["max_output_bytes_per_source"]
    return resolve_config_if_needed(merged)


def iter_source(source: dict[str, Any]) -> Iterable[dict[str, Any]]:
    kwargs = dataset_kwargs(source, source["split"], bool(source["streaming"]))
    return load_dataset(**kwargs)


def write_source(
    source: dict[str, Any],
    output_dir: Path,
    cleaning: dict[str, Any],
    splits: dict[str, float],
    seen_hashes: set[str],
    seed: int,
) -> Counters:
    counters = Counters()
    source_name = source["name"]
    rng = random.Random(f"{seed}:{source_name}")
    out_paths = {
        split: output_dir / split / f"{source_name}.jsonl.zst"
        for split in ("train", "val", "test")
    }
    writers = {split: open_jsonl_writer(path) for split, path in out_paths.items()}
    max_docs = source.get("max_docs")
    max_output_bytes = source.get("max_output_bytes")
    started = time.time()

    try:
        stream = iter_source(source)
        progress = tqdm(desc=source_name, unit="doc")
        for row in stream:
            counters.seen += 1
            text = normalize_text(first_text(row, source.get("text_field")))
            ok, reason = quality_ok(text, cleaning)
            if not ok:
                if reason == "empty":
                    counters.skipped_empty += 1
                elif reason == "short":
                    counters.skipped_short += 1
                elif reason == "long":
                    counters.skipped_long += 1
                else:
                    counters.skipped_quality += 1
                progress.update(1)
                continue

            min_score = source.get("min_score")
            if min_score is not None:
                score = row.get("score")
                if score is None or float(score) < float(min_score):
                    counters.skipped_score += 1
                    progress.update(1)
                    continue

            min_int_score = source.get("min_int_score")
            if min_int_score is not None:
                score = row.get("int_score")
                if score is None or int(score) < int(min_int_score):
                    counters.skipped_score += 1
                    progress.update(1)
                    continue

            doc_hash = stable_doc_hash(text)
            if doc_hash in seen_hashes:
                counters.skipped_duplicate += 1
                progress.update(1)
                continue
            seen_hashes.add(doc_hash)

            source_id = deep_get(row, source.get("id_field")) or row.get("id") or row.get("url") or doc_hash
            split = assign_split(doc_hash, splits)
            record = {
                "id": str(source_id),
                "source": source_name,
                "dataset": source["dataset"],
                "dataset_revision": source.get("revision"),
                "config": source.get("config"),
                "lang": source.get("lang"),
                "license": source.get("license"),
                "quality_note": source.get("quality_note"),
                "doc_hash": doc_hash,
                "text": text,
            }
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            written_bytes = writers[split].write(line)
            counters.written += 1
            counters.bytes_written += written_bytes

            if counters.written % 100 == 0:
                progress.set_postfix(
                    written=counters.written,
                    mb=round(counters.bytes_written / 1_000_000, 1),
                    elapsed=f"{time.time() - started:.0f}s",
                )
            if counters.written % 10000 == 0:
                for writer in writers.values():
                    flush = getattr(writer, "flush", None)
                    if flush is not None:
                        flush()
            if counters.written % 100000 == 0:
                print(
                    f"[flush] {source_name} written={counters.written} "
                    f"bytes={counters.bytes_written}",
                    flush=True,
                )
            progress.update(1)

            if max_docs is not None and counters.written >= int(max_docs):
                break
            if max_output_bytes is not None and counters.bytes_written >= int(max_output_bytes):
                break
            if rng.random() < -1.0:
                pass
        progress.close()
    finally:
        for writer in writers.values():
            writer.close()

    return counters


def write_manifest(
    output_dir: Path,
    config_path: Path,
    profile: str,
    summaries: dict[str, Counters],
    source_configs: dict[str, dict[str, Any]],
) -> None:
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": str(config_path),
        "profile": profile,
        "sources": {
            name: counters.__dict__
            for name, counters in summaries.items()
        },
        "source_configs": source_configs,
    }
    path = output_dir / f"manifest.{profile}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a mixed Chinese/English base pretraining corpus.")
    parser.add_argument("--config", default="configs/base_corpus.yaml", type=Path)
    parser.add_argument("--profile", default="smoke", choices=("smoke", "pilot", "full"))
    parser.add_argument("--sources", nargs="*", help="Optional source names to include.")
    parser.add_argument("--output-dir", type=Path, help="Override output directory.")
    parser.add_argument("--keep-going", action="store_true", help="Continue when one source fails.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = args.output_dir or Path(cfg["output_dir"])
    profile_limits = cfg["profiles"][args.profile]
    requested = set(args.sources or [])

    output_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    summaries: dict[str, Counters] = {}
    source_configs: dict[str, dict[str, Any]] = {}

    for raw_source in cfg["sources"]:
        if not raw_source.get("enabled", True):
            continue
        if requested and raw_source["name"] not in requested:
            continue
        source = merged_source(cfg["defaults"], raw_source, profile_limits)
        source_configs[source["name"]] = {
            key: source.get(key)
            for key in ("dataset", "revision", "config", "split", "lang", "license")
        }
        print(
            f"\n[source] {source['name']} dataset={source['dataset']} "
            f"revision={source.get('revision')} config={source.get('config')} split={source['split']}"
        )
        try:
            summaries[source["name"]] = write_source(
                source=source,
                output_dir=output_dir,
                cleaning=cfg["cleaning"],
                splits=cfg["splits"],
                seen_hashes=seen_hashes,
                seed=int(cfg["seed"]),
            )
        except Exception as exc:
            print(f"[error] {source['name']} failed: {exc}", file=sys.stderr)
            if not args.keep_going:
                raise

    write_manifest(output_dir, args.config, args.profile, summaries, source_configs)
    print("\nSummary:")
    for name, counters in summaries.items():
        print(f"  {name}: seen={counters.seen} written={counters.written} bytes={counters.bytes_written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

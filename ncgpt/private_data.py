from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import zstandard as zstd


SUPPORTED_EXTENSIONS = {".txt", ".md", ".jsonl"}
DEFAULT_TEXT_FIELDS = ("text", "content", "body", "document", "article")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
INLINE_SPACE_RE = re.compile(r"[ \t\f\v]+")
PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n+")
SENTENCE_END_RE = re.compile(r"(?<=[。！？.!?])")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_private_text(text: str) -> str:
    text = CONTROL_RE.sub("", text.replace("\ufeff", "").replace("\u3000", " "))
    lines: list[str] = []
    previous_blank = False
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = INLINE_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            if lines and not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(line)
        previous_blank = False
    return "\n".join(lines).strip()


def _split_oversized_line(text: str, max_chars: int) -> list[str]:
    sentences = [part.strip() for part in SENTENCE_END_RE.split(text) if part.strip()]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
            continue
        if current and len(current) + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        pieces.append(current)
    return pieces


def _split_oversized_piece(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            units.append(line)
        else:
            units.extend(_split_oversized_line(line, max_chars))

    pieces: list[str] = []
    current: list[str] = []
    current_chars = 0
    for unit in units:
        separator_chars = 1 if current else 0
        if current and current_chars + separator_chars + len(unit) > max_chars:
            pieces.append("\n".join(current))
            current = []
            current_chars = 0
            separator_chars = 0
        current.append(unit)
        current_chars += separator_chars + len(unit)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_private_text(text: str, min_chars: int = 1000, max_chars: int = 20000) -> list[str]:
    if min_chars <= 0 or max_chars < min_chars:
        raise ValueError("require 0 < min_chars <= max_chars")
    normalized = normalize_private_text(text)
    if not normalized:
        return []

    pieces: list[str] = []
    for paragraph in PARAGRAPH_BREAK_RE.split(normalized):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_oversized_piece(paragraph, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0
    for piece in pieces:
        separator_chars = 2 if current else 0
        if current and current_chars + separator_chars + len(piece) > max_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_chars = 0
            separator_chars = 0
        current.append(piece)
        current_chars += separator_chars + len(piece)
    if current:
        chunks.append("\n\n".join(current))

    if len(chunks) >= 2 and len(chunks[-1]) < min_chars:
        merged = chunks[-2] + "\n\n" + chunks[-1]
        if len(merged) <= max_chars:
            chunks[-2:] = [merged]
    if len(chunks) == 1 and len(chunks[0]) < min_chars:
        return []
    return chunks


def deep_get(row: dict[str, Any], field: str) -> Any:
    value: Any = row
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def discover_private_files(inputs: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        candidates = [path] if path.is_file() else path.rglob("*")
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.add(candidate.resolve())
    if not files:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"no supported private-data files found ({supported})")
    return sorted(files, key=lambda item: str(item).lower())


def iter_private_documents(
    path: Path,
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS,
) -> Iterator[tuple[str, str | None]]:
    if path.suffix.lower() in {".txt", ".md"}:
        yield path.name, path.read_text(encoding="utf-8-sig")
        return

    with path.open("r", encoding="utf-8-sig") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path.name} at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                yield f"{path.name}:{line_number}", None
                continue
            text = None
            for field in text_fields:
                value = deep_get(row, field)
                if isinstance(value, str) and value.strip():
                    text = value
                    break
            yield f"{path.name}:{line_number}", text


def assign_split(key: str, splits: dict[str, float], seed: int) -> str:
    ratios = [float(value) for value in splits.values()]
    if not splits or any(not math.isfinite(value) or value < 0 for value in ratios):
        raise ValueError("split ratios must be finite and non-negative")
    total = sum(ratios)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split ratios must sum to 1.0, got {total}")
    value = int(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()[:16], 16)
    position = value / float(0xFFFFFFFFFFFFFFFF)
    cumulative = 0.0
    for split, ratio in splits.items():
        cumulative += float(ratio)
        if position < cumulative:
            return split
    return next(reversed(splits))


def prepare_continued_corpus(
    inputs: Iterable[Path],
    output_dir: Path,
    source_name: str = "private_fiction",
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS,
    min_chars: int = 1000,
    max_chars: int = 20000,
    splits: dict[str, float] | None = None,
    seed: int = 20260812,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source_name):
        raise ValueError(
            "source_name may contain only letters, digits, dot, underscore, and hyphen"
        )
    splits = splits or {"train": 0.98, "val": 0.01, "test": 0.01}
    enabled_splits = [name for name, ratio in splits.items() if float(ratio) > 0]
    if "train" not in enabled_splits:
        raise ValueError("train split must have a positive ratio")
    assign_split("validation", splits, seed)

    files = discover_private_files(inputs)
    output_dir = Path(output_dir)
    output_paths = {
        split: output_dir / split / f"{source_name}.jsonl.zst"
        for split in enabled_splits
    }
    manifest_path = output_dir / "manifest.json"
    managed_paths = [*output_paths.values(), manifest_path]
    existing = [path for path in managed_paths if path.exists()]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"private corpus outputs already exist: {joined}; pass --overwrite")

    tmp_paths = {
        split: path.with_suffix(path.suffix + ".tmp")
        for split, path in output_paths.items()
    }
    for path in [*output_paths.values(), *tmp_paths.values()]:
        path.parent.mkdir(parents=True, exist_ok=True)
    for path in tmp_paths.values():
        if path.exists():
            path.unlink()

    stats: dict[str, Any] = {
        "files": len(files),
        "documents_seen": 0,
        "documents_without_text": 0,
        "documents_too_short": 0,
        "duplicate_chunks": 0,
        "chunks": 0,
        "characters": 0,
        "splits": {
            split: {"chunks": 0, "characters": 0}
            for split in enabled_splits
        },
    }
    seen_hashes: set[str] = set()
    writers: dict[str, Any] = {}
    started = time.time()

    try:
        for split, path in tmp_paths.items():
            writers[split] = zstd.open(path, mode="wt", encoding="utf-8")
        try:
            for file_path in files:
                for document_id, raw_text in iter_private_documents(file_path, text_fields):
                    stats["documents_seen"] += 1
                    if not isinstance(raw_text, str):
                        stats["documents_without_text"] += 1
                        continue
                    chunks = chunk_private_text(raw_text, min_chars=min_chars, max_chars=max_chars)
                    if not chunks:
                        stats["documents_too_short"] += 1
                        continue
                    for chunk_index, chunk in enumerate(chunks):
                        doc_hash = stable_text_hash(chunk)
                        if doc_hash in seen_hashes:
                            stats["duplicate_chunks"] += 1
                            continue
                        seen_hashes.add(doc_hash)
                        global_index = int(stats["chunks"])
                        if global_index < len(enabled_splits):
                            split = enabled_splits[global_index]
                        else:
                            split = assign_split(
                                f"{document_id}:{chunk_index}:{doc_hash}",
                                splits,
                                seed,
                            )
                        record = {
                            "id": doc_hash,
                            "source": source_name,
                            "dataset": "private-user-provided",
                            "source_file": file_path.name,
                            "source_document": document_id,
                            "chunk_index": chunk_index,
                            "license": "private/user-provided; do not distribute",
                            "doc_hash": doc_hash,
                            "text": chunk,
                        }
                        writers[split].write(
                            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                        )
                        stats["chunks"] += 1
                        stats["characters"] += len(chunk)
                        stats["splits"][split]["chunks"] += 1
                        stats["splits"][split]["characters"] += len(chunk)

            missing_splits = [
                split
                for split, split_stats in stats["splits"].items()
                if int(split_stats["chunks"]) == 0
            ]
            if missing_splits:
                raise ValueError(
                    f"not enough usable chunks to populate splits: {missing_splits}; "
                    "add data or reduce min_chars/max_chars"
                )
        finally:
            for writer in writers.values():
                writer.close()
            writers.clear()

        for split, tmp_path in tmp_paths.items():
            os.replace(tmp_path, output_paths[split])
    finally:
        for writer in writers.values():
            writer.close()
        for path in tmp_paths.values():
            if path.exists():
                path.unlink()

    manifest = {
        "schema_version": 1,
        "mode": "continued_pretraining",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "private": True,
        "redistribution": "do_not_distribute",
        "source_name": source_name,
        "seed": seed,
        "chunking": {"min_chars": min_chars, "max_chars": max_chars},
        "splits": splits,
        "inputs": [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        ],
        "outputs": {
            split: {
                "path": str(path),
                "bytes": path.stat().st_size,
                **stats["splits"][split],
            }
            for split, path in output_paths.items()
        },
        "stats": stats,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

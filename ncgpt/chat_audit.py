from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ncgpt.private_data import deep_get, sha256_file


PII_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "phone_cn": re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"),
    "id_cn": re.compile(r"(?<!\d)\d{17}[0-9Xx](?!\d)"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE),
}
STANDARD_ROLES = {"system", "user", "assistant", "tool"}


def _safe_role(value: Any) -> str:
    if not isinstance(value, str):
        return "missing"
    normalized = value.strip().lower()
    return normalized if normalized in STANDARD_ROLES else "other"


def _audit_text(text: str, pii_counts: Counter[str]) -> bool:
    found = False
    for name, pattern in PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            pii_counts[name] += len(matches)
            found = True
    return found


def audit_chat_jsonl(
    inputs: Iterable[Path],
    messages_field: str = "messages",
    role_field: str = "role",
    content_field: str = "content",
    conversation_id_field: str = "conversation_id",
) -> dict[str, Any]:
    files = sorted({Path(path).resolve() for path in inputs}, key=lambda item: str(item).lower())
    if not files:
        raise ValueError("at least one chat JSONL file is required")
    for path in files:
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.lower() != ".jsonl":
            raise ValueError(f"chat audit currently supports .jsonl only: {path}")

    counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    pii_counts: Counter[str] = Counter()
    conversation_ids: set[str] = set()
    started = time.time()

    def record_message(message: dict[str, Any]) -> None:
        counts["messages"] += 1
        role_counts[_safe_role(deep_get(message, role_field))] += 1
        content = deep_get(message, content_field)
        if not isinstance(content, str):
            counts["messages_without_text"] += 1
            return
        counts["content_characters"] += len(content)
        if _audit_text(content, pii_counts):
            counts["messages_with_possible_pii"] += 1

    for path in files:
        with path.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                if not line.strip():
                    continue
                counts["rows"] += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    counts["invalid_json_rows"] += 1
                    continue
                if not isinstance(row, dict):
                    counts["non_object_rows"] += 1
                    continue
                field_counts.update(str(key) for key in row.keys())
                conversation_id = deep_get(row, conversation_id_field)
                if conversation_id is not None:
                    digest = hashlib.sha256(str(conversation_id).encode("utf-8")).hexdigest()
                    conversation_ids.add(digest)

                messages = deep_get(row, messages_field)
                if isinstance(messages, list):
                    counts["conversation_rows"] += 1
                    for message in messages:
                        if isinstance(message, dict):
                            record_message(message)
                        else:
                            counts["invalid_messages"] += 1
                    continue

                role = deep_get(row, role_field)
                content = deep_get(row, content_field)
                if role is not None or content is not None:
                    counts["flat_message_rows"] += 1
                    record_message(row)
                    continue

                counts["unknown_schema_rows"] += 1

    return {
        "schema_version": 1,
        "mode": "chat_sft_audit",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "private": True,
        "contains_raw_content": False,
        "fields": {
            "messages": messages_field,
            "role": role_field,
            "content": content_field,
            "conversation_id": conversation_id_field,
        },
        "inputs": [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in files
        ],
        "counts": dict(sorted(counts.items())),
        "top_level_fields": dict(field_counts.most_common()),
        "roles": dict(sorted(role_counts.items())),
        "possible_pii_occurrences": {
            name: int(pii_counts.get(name, 0))
            for name in PII_PATTERNS
        },
        "unique_conversation_ids": len(conversation_ids),
        "elapsed_seconds": round(time.time() - started, 3),
        "notes": [
            "PII detection is heuristic and reports counts only.",
            "No message text or conversation identifier is included in this report.",
            "Schema audit does not make the data ready for SFT; normalization and "
            "assistant-loss masking come later.",
        ],
    }

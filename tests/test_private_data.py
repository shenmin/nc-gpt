from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import zstandard as zstd

from ncgpt.chat_audit import audit_chat_jsonl
from ncgpt.private_data import (
    assign_split,
    chunk_private_text,
    iter_private_documents,
    normalize_private_text,
    prepare_continued_corpus,
)


def read_jsonl_zst(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        with io.TextIOWrapper(reader, encoding="utf-8") as text:
            for line in text:
                rows.append(json.loads(line))
    return rows


class ContinuedCorpusTests(unittest.TestCase):
    def test_jsonl_falls_back_from_empty_text_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.jsonl"
            path.write_text(
                json.dumps({"text": " ", "content": "fallback content"}) + "\n",
                encoding="utf-8",
            )
            documents = list(iter_private_documents(path))
            self.assertEqual(documents[0][1], "fallback content")

    def test_split_ratios_reject_negative_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            assign_split("key", {"train": 1.1, "val": -0.1}, seed=1)

    def test_normalize_and_chunk_text(self) -> None:
        normalized = normalize_private_text("\ufeff  第一段。\t\x00\r\n\r\n  第二段！  ")
        self.assertEqual(normalized, "第一段。\n\n第二段！")

        text = "\n\n".join(f"第{index}段。" + "内容。" * 12 for index in range(8))
        chunks = chunk_private_text(text, min_chars=20, max_chars=80)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(20 <= len(chunk) <= 80 for chunk in chunks))

        text_with_short_tail = "长句。" * 20 + "\n\n尾声。"
        tail_chunks = chunk_private_text(text_with_short_tail, min_chars=10, max_chars=60)
        self.assertTrue(tail_chunks[-1].endswith("尾声。"))

        multiline = "\n".join(f"第{index}行。" * 4 for index in range(8))
        multiline_chunks = chunk_private_text(multiline, min_chars=10, max_chars=50)
        self.assertTrue(any("\n" in chunk for chunk in multiline_chunks))

    def test_prepare_corpus_writes_all_splits_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fiction.txt"
            paragraphs = [
                f"第{index}章。" + f"这是第{index}章的独立内容。" * 8
                for index in range(8)
            ]
            source.write_text("\n\n".join([*paragraphs, paragraphs[0]]), encoding="utf-8")

            output_dir = root / "prepared"
            manifest = prepare_continued_corpus(
                inputs=[source],
                output_dir=output_dir,
                min_chars=20,
                max_chars=120,
            )

            all_rows: list[dict[str, object]] = []
            for split in ("train", "val", "test"):
                rows = read_jsonl_zst(output_dir / split / "private_fiction.jsonl.zst")
                self.assertGreaterEqual(len(rows), 1)
                all_rows.extend(rows)
            hashes = [str(row["doc_hash"]) for row in all_rows]
            self.assertEqual(len(hashes), len(set(hashes)))
            self.assertEqual(manifest["stats"]["chunks"], len(all_rows))
            self.assertTrue(all(row["dataset"] == "private-user-provided" for row in all_rows))

    def test_prepare_corpus_removes_temporary_files_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "broken.jsonl"
            source.write_text("{not-json}\n", encoding="utf-8")
            output_dir = root / "prepared"

            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                prepare_continued_corpus(
                    inputs=[source],
                    output_dir=output_dir,
                    min_chars=10,
                    max_chars=100,
                )

            self.assertEqual(list(output_dir.rglob("*.tmp")), [])
            self.assertEqual(list(output_dir.rglob("*.jsonl.zst")), [])


class ChatAuditTests(unittest.TestCase):
    def test_audit_counts_without_exposing_content_or_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat.jsonl"
            rows = [
                {
                    "conversation_id": "conversation-secret-1",
                    "messages": [
                        {"role": "user", "content": "write to private@example.com"},
                        {"role": "assistant", "content": "sample-private-answer"},
                    ],
                },
                {
                    "conversation_id": "conversation-secret-2",
                    "role": "owner",
                    "content": "phone 13800138000",
                },
            ]
            payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            path.write_text(payload + "\n{invalid-json}\n", encoding="utf-8")

            report = audit_chat_jsonl([path])
            serialized = json.dumps(report, ensure_ascii=False)

            self.assertEqual(report["counts"]["rows"], 3)
            self.assertEqual(report["counts"]["messages"], 3)
            self.assertEqual(report["counts"]["invalid_json_rows"], 1)
            self.assertEqual(report["roles"], {"assistant": 1, "other": 1, "user": 1})
            self.assertEqual(report["possible_pii_occurrences"]["email"], 1)
            self.assertEqual(report["possible_pii_occurrences"]["phone_cn"], 1)
            self.assertEqual(report["unique_conversation_ids"], 2)
            self.assertNotIn("sample-private-answer", serialized)
            self.assertNotIn("conversation-secret", serialized)
            self.assertNotIn("private@example.com", serialized)


if __name__ == "__main__":
    unittest.main()

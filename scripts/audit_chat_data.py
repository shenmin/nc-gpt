from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.chat_audit import audit_chat_jsonl
from ncgpt.utils import configure_stdout, save_json


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description=(
            "Audit private chat JSONL structure and possible PII without emitting message text."
        )
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/private/reports/chat_audit.json"))
    parser.add_argument("--messages-field", default="messages")
    parser.add_argument("--role-field", default="role")
    parser.add_argument("--content-field", default="content")
    parser.add_argument("--conversation-id-field", default="conversation_id")
    args = parser.parse_args()

    report = audit_chat_jsonl(
        inputs=args.input,
        messages_field=args.messages_field,
        role_field=args.role_field,
        content_field=args.content_field,
        conversation_id_field=args.conversation_id_field,
    )
    save_json(args.output, report)
    safe_summary = {
        "output": str(args.output),
        "counts": report["counts"],
        "roles": report["roles"],
        "possible_pii_occurrences": report["possible_pii_occurrences"],
    }
    print(json.dumps(safe_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

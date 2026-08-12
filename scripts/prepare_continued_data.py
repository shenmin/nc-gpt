from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncgpt.private_data import DEFAULT_TEXT_FIELDS, prepare_continued_corpus
from ncgpt.utils import configure_stdout


def main() -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Prepare private fiction/domain text for continued pretraining."
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/private/cpt_corpus"))
    parser.add_argument("--source-name", default="private_fiction")
    parser.add_argument("--text-fields", nargs="+", default=list(DEFAULT_TEXT_FIELDS))
    parser.add_argument("--min-chars", type=int, default=1000)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--train-ratio", type=float, default=0.98)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--test-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = prepare_continued_corpus(
        inputs=args.input,
        output_dir=args.output_dir,
        source_name=args.source_name,
        text_fields=tuple(args.text_fields),
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        splits={"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        seed=args.seed,
        overwrite=args.overwrite,
    )
    summary = {
        "output_dir": str(args.output_dir),
        "files": manifest["stats"]["files"],
        "documents_seen": manifest["stats"]["documents_seen"],
        "chunks": manifest["stats"]["chunks"],
        "characters": manifest["stats"]["characters"],
        "duplicates": manifest["stats"]["duplicate_chunks"],
        "splits": manifest["stats"]["splits"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

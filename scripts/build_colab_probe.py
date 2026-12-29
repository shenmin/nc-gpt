"""Build a standalone synthetic GPU benchmark from the four required modules."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULES = ("ncgpt/__init__.py", "ncgpt/model.py", "ncgpt/data.py", "ncgpt/utils.py")
OUTPUT = Path("build/nc-gpt2-gpu-probe.ipynb")


def build(root: Path = ROOT) -> Path:
    notebook = json.loads((root / "notebooks/colab_gpu_probe.ipynb").read_text(encoding="utf-8"))
    cell, = (c for c in notebook["cells"] if c["id"] == "probe-sources")
    sources = {p: (root / p).read_text(encoding="utf-8") for p in MODULES}
    cell["source"] = ("#@title Embedded nc-GPT benchmark code\nPROBE_SOURCES = "
                      + json.dumps(sources, ensure_ascii=True, indent=2)).splitlines(True)
    cell["metadata"]["cellView"] = "form"
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            c["execution_count"] = None
            c["outputs"] = []
    output = root / OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build())

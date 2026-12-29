from __future__ import annotations

import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ncgpt.model import GPTConfig, estimate_num_parameters
from ncgpt.utils import load_yaml
from scripts import build_colab_probe as probe
from scripts.train import resolve_training_schedule


class GPUProbeTests(unittest.TestCase):
    def test_probe_is_source_only_and_matches_local_example(self) -> None:
        modules = {"ncgpt/__init__.py", "ncgpt/model.py", "ncgpt/data.py", "ncgpt/utils.py"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in sorted(modules | {"notebooks/colab_gpu_probe.ipynb"}):
                (root / name).parent.mkdir(exist_ok=True)
                shutil.copyfile(probe.ROOT / name, root / name)
            notebook = json.loads(probe.build(root).read_text(encoding="utf-8"))

        code = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                code[cell["id"]] = ast.parse("".join(cell["source"]))
        sources = ast.literal_eval(code["probe-sources"].body[0].value)
        self.assertEqual(set(sources), modules)
        for name, source in sources.items():
            self.assertEqual(source, (probe.ROOT / name).read_text(encoding="utf-8"))

        cfg = load_yaml(probe.ROOT / "configs/train_2p15b.yaml")
        model = code["run"].body[0].value
        self.assertEqual({k.arg: ast.literal_eval(k.value) for k in model.keywords}, cfg["model"])
        self.assertEqual(estimate_num_parameters(GPTConfig(**cfg["model"])), 2_151_843_840)
        schedule = resolve_training_schedule(
            cfg["train"], {"splits": {"train": {"tokens": 100_000}}}, cfg["model"]["block_size"]
        )
        self.assertEqual(schedule["tokens_per_step"], 65_536)
        self.assertEqual(schedule["resolved_max_iters"], 523_786)

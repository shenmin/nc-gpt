from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ncgpt.data import DataModule
from ncgpt.model import GPT, GPTConfig, estimate_num_parameters
from ncgpt.utils import get_lr


class ModelTests(unittest.TestCase):
    def test_forward_and_parameter_count(self) -> None:
        config = GPTConfig(
            vocab_size=64,
            block_size=8,
            n_layer=2,
            n_head=2,
            n_embd=16,
        )
        model = GPT(config)
        inputs = torch.randint(0, config.vocab_size, (2, config.block_size))
        logits, loss = model(inputs, inputs)

        self.assertEqual(logits.shape, (2, config.block_size, config.vocab_size))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(estimate_num_parameters(config), sum(p.numel() for p in model.parameters()))

    def test_context_limit(self) -> None:
        model = GPT(GPTConfig(vocab_size=32, block_size=4, n_layer=1, n_head=1, n_embd=8))
        with self.assertRaisesRegex(ValueError, "exceeds block_size"):
            model(torch.zeros((1, 5), dtype=torch.long))


class DataTests(unittest.TestCase):
    def test_memmap_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            values = np.arange(128, dtype=np.uint16) % 64
            token_path = data_dir / "train.bin"
            values.tofile(token_path)
            manifest = {
                "vocab_size": 64,
                "eot_id": 1,
                "dtype": "uint16",
                "splits": {
                    "train": {
                        "path": str(token_path.resolve()),
                        "dtype": "uint16",
                        "tokens": int(values.size),
                        "bytes": int(values.nbytes),
                    }
                },
            }
            (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            with DataModule(data_dir, block_size=8, device=torch.device("cpu")) as data:
                inputs, targets = data.get_batch("train", batch_size=3)

                self.assertEqual(inputs.shape, (3, 8))
                self.assertEqual(targets.shape, (3, 8))
                self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))


class ScheduleTests(unittest.TestCase):
    def test_cosine_schedule_boundaries(self) -> None:
        self.assertEqual(get_lr(0, 1.0, 0.1, 10, 100), 0.1)
        self.assertEqual(get_lr(9, 1.0, 0.1, 10, 100), 1.0)
        self.assertAlmostEqual(get_lr(100, 1.0, 0.1, 10, 100), 0.1)
        self.assertEqual(get_lr(101, 1.0, 0.1, 10, 100), 0.1)


if __name__ == "__main__":
    unittest.main()

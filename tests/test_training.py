from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from ncgpt.model import GPT, GPTConfig
from scripts.train import load_initial_weights, maybe_resume, resolve_training_schedule


class TrainingScheduleTests(unittest.TestCase):
    def test_resolve_schedule_from_epochs(self) -> None:
        train_cfg = {
            "batch_size": 2,
            "gradient_accumulation_steps": 5,
            "max_iters": None,
            "max_epochs": 2.1,
            "warmup_iters": None,
            "warmup_ratio": 0.1,
            "lr_decay_iters": None,
        }
        manifest = {"splits": {"train": {"tokens": 10_000}}}

        resolved = resolve_training_schedule(train_cfg, manifest, block_size=100)

        self.assertEqual(resolved["tokens_per_step"], 1_000)
        self.assertEqual(resolved["resolved_max_iters"], 21)
        self.assertEqual(resolved["resolved_warmup_iters"], 3)
        self.assertEqual(resolved["resolved_lr_decay_iters"], 21)
        self.assertAlmostEqual(resolved["effective_epochs"], 2.1)
        self.assertEqual(train_cfg["max_iters"], 21)


class WeightInitializationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GPTConfig(
            vocab_size=32,
            block_size=8,
            n_layer=1,
            n_head=2,
            n_embd=8,
        )

    def write_release(self, path: Path) -> GPT:
        source = GPT(self.config)
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(0.125)
        torch.save(
            {
                "format": "ncgpt.release.v1",
                "model": source.state_dict(),
                "config": {"model": asdict(self.config)},
                "iter_num": 42,
                "source_checkpoint_created_at": "2026-08-12T00:00:00+0800",
            },
            path,
        )
        return source

    def test_load_initial_weights_strictly_without_optimizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            source = self.write_release(path)
            target = GPT(self.config)

            metadata = load_initial_weights(path, target, asdict(self.config))

            self.assertEqual(metadata["source_iter_num"], 42)
            self.assertFalse(metadata["optimizer_loaded"])
            for source_parameter, target_parameter in zip(
                source.parameters(), target.parameters(), strict=True
            ):
                self.assertTrue(torch.equal(source_parameter, target_parameter))

    def test_load_initial_weights_rejects_structure_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            self.write_release(path)
            expected = asdict(self.config)
            expected["n_layer"] = 2

            with self.assertRaisesRegex(ValueError, "n_layer"):
                load_initial_weights(path, GPT(self.config), expected)

    def test_release_checkpoint_cannot_be_resumed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            self.write_release(path)
            model = GPT(self.config)
            optimizer = torch.optim.AdamW(model.parameters())

            with self.assertRaisesRegex(KeyError, "use --init-from"):
                maybe_resume(path, model, optimizer, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

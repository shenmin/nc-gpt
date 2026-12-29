from __future__ import annotations

import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from ncgpt.model import GPT, GPTConfig
from ncgpt.utils import save_checkpoint
from scripts.train import load_initial_weights, maybe_resume, resolve_training_schedule, sample_text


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

    def test_diagnostic_sampling_preserves_rng_across_save_boundary(self) -> None:
        model = GPT(self.config)
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        before = torch.get_rng_state().clone()
        sample_text(model, tokenizer, "fixture", 3, 1.0, 4, torch.device("cpu"))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(model.training)

    def test_resume_restores_random_streams_and_accepts_older_checkpoints(self) -> None:
        def draw():
            return random.random(), np.random.randint(100000), torch.rand(4).tolist()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            model = GPT(self.config)
            optimizer = torch.optim.AdamW(model.parameters())
            device = torch.device("cpu")
            save_checkpoint(path, model, optimizer, {}, 17, 2.5)
            expected = draw()
            draw()
            self.assertEqual(maybe_resume(path, model, optimizer, device), (17, 2.5))
            self.assertEqual(draw(), expected)

            legacy = torch.load(path, map_location=device, weights_only=True)
            del legacy["rng"]
            torch.save(legacy, path)
            self.assertEqual(maybe_resume(path, model, optimizer, device), (17, 2.5))

    def test_activation_recomputation_stride_is_runtime_only(self) -> None:
        self.config.n_layer = 3
        self.config.gradient_checkpointing = True
        model = GPT(self.config)
        tokens = torch.tensor([[1, 2, 3]])
        for stride, calls in ((0, 0), (1, 3), (2, 2)):
            with self.subTest(stride=stride), patch("ncgpt.model.checkpoint", wraps=checkpoint) as run:
                model.checkpoint_stride = stride
                model(tokens)
                self.assertEqual(run.call_count, calls)
        self.assertNotIn("checkpoint_stride", model.state_dict())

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

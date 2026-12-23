import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from experiment.config import Arm, Stage, Suite
from experiment.metrics import prepare
from experiment.runner import Run
from helpers import tiny
from reasoning.layout import Layout
from tasks.arithmetic import Arithmetic
from tasks.task import Example, splits
from tasks.traversal import Traversal
from training.checkpoint import weights
from training.curriculum import Progress
from training.trainer import Trainer


class TrainingTests(unittest.TestCase):
    def test_holdout_is_stable_as_training_grows(self):
        small = splits(Traversal(), 42, validation=8, test=8, train=8)
        large = splits(Traversal(), 42, validation=8, test=8, train=256)
        self.assertEqual(small["validation"], large["validation"])
        self.assertEqual(small["test"], large["test"])
        self.assertEqual(small["train"], large["train"][:8])
        self.assertEqual(len({Example.load(e).key for rows in large.values() for e in rows}), 272)

    def test_accumulation_weights_each_target_token_equally(self):
        model, encoder = tiny()
        other = deepcopy(model)
        examples = [Example("prompt", text) for text in ["a", "aaaaaa", "bc", "abc"]]
        layout = Layout(2)
        Trainer(model, 1e-4).step([encoder.batch(examples, layout)])
        Trainer(other, 1e-4).step([encoder.batch(examples[:2], layout), encoder.batch(examples[2:], layout)])
        for full, partial in zip(model.adapter.parameters(), other.adapter.parameters(), strict=True):
            if full.requires_grad:
                self.assertIsNotNone(full.grad)
                torch.testing.assert_close(full.grad, partial.grad, atol=2e-6, rtol=1e-4)

    def test_stalled_gate_stops(self):
        progress = Progress()
        stage = Stage("first", Layout(1), 6, 0.8)
        for step in range(1, 4):
            progress.step = step
            progress.observe(stage, {"accuracy": 0.5}, 2, False)
        self.assertEqual(progress.status, "stopped")
        self.assertEqual(progress.stage, 0)

    def test_resume_reproduces_training_and_discards_uncommitted_logs(self):
        arm = Arm("trial", (Stage("first", Layout(1), 4),), normalize=True)
        suite = Suite(Arithmetic(), (arm,), train_size=6, validation_size=2, test_size=2,
                      limit=3, interval=2, accumulation=1, rank=4, benchmark_size=0)
        config = dict(experiment="arithmetic", source="tiny", revision=None)

        def start(root):
            model, encoder = tiny()
            return Run(root, config, suite, arm, model.adapter.unload(), encoder, None)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("full", "paused"):
                prepare(root / name, suite, config)
            full = start(root / "full")
            full.fit(float("inf"))
            interrupted = start(root / "paused")
            with patch("experiment.runner.perf_counter", side_effect=lambda: interrupted.progress.update // 3):
                self.assertEqual(interrupted.fit(1), "paused")
            self.assertEqual(interrupted.progress.update, 3)
            path = interrupted.path / "metrics.jsonl"
            with path.open("a") as stream:
                stream.write("partial")
            resumed = start(root / "paused")
            self.assertEqual(resumed.progress.update, 3)
            self.assertEqual(resumed.fit(float("inf")), "complete")
            for key, value in weights(full.model).items():
                torch.testing.assert_close(weights(resumed.model)[key], value, rtol=0, atol=0)
            self.assertEqual((full.path / "predictions.jsonl").read_text(),
                             (resumed.path / "predictions.jsonl").read_text())
            def losses(path):
                return [r["loss"] for line in path.read_text().splitlines() if "loss" in (r := json.loads(line))]
            self.assertEqual(losses(path), losses(full.path / "metrics.jsonl"))

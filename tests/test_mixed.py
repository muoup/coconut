import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from evaluation.interventions import interventions
from experiment.config import Arm, Stage, Suite
from experiment.metrics import prepare
from experiment.runner import Run
from helpers import tiny
from reasoning.layout import Layout
from tasks.mixture import Mixture
from tasks.openthink import OpenThink, hint
from tasks.task import Example, splits
from tasks.traversal import Traversal


class MixedTests(unittest.TestCase):
    def test_teacher_prefix_excludes_conclusion_and_earlier_answer(self):
        self.assertEqual(hint("Add five. It gives 11. Check.\nFinal answer: 11", "11"), "Add five.")
        self.assertEqual(hint("Start at 110. Add three.\nFinal answer: 11", "11"), "Start at 110.")
        self.assertFalse(hint("Just a conclusion.\nFinal answer: 4", "4"))
        self.assertFalse(hint("Missing a marker.", "42"))

    def test_mixture_and_shuffling(self):
        _, encoder = tiny()
        task = Mixture({"openthink": (OpenThink(), 2), "traversal": (Traversal(), 1)})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            rows = [dict(agree=True, question=f"Question {i}", answer="11", category="code-trace",
                         trace="First step. Now done.\nFinal answer: 11", subtopic="a") for i in range(20)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows + rows))
            with patch("tasks.openthink.hf_hub_download", return_value=path):
                data = splits(task, 42, encoder=encoder, limit=12, validation=6, test=6, train=12)
        self.assertEqual(len({Example.load(row).key for rows in data.values() for row in rows}), 24)
        examples = [Example.load(row) for row in data["train"]]
        sources = [e.metadata["source"] for e in examples]
        self.assertEqual(Counter(sources), {"openthink": 8, "traversal": 4})
        for example in examples:
            self.assertTrue(task.score(example, example.answer)["correct"])
        states = torch.arange(12, dtype=torch.float).view(12, 1, 1)
        controls = interventions(task, examples, Layout(1), states)
        order = next(change[0] for name, _, change, _ in controls if name == "shuffled")
        for index, donor in enumerate(order.flatten().int().tolist()):
            self.assertNotEqual(index, donor)
            self.assertEqual(sources[index], sources[donor])

    def test_pause_preserves_pending_validation_and_cumulative_budget(self):
        arm = Arm("learned", (Stage("mixed", Layout(4), 8),), gate_lr=1e-4, alignment_weight=1)
        suite = Suite(Traversal(), (arm,), train_size=8, validation_size=2, test_size=2, rank=4,
                      interval=1, accumulation=1, benchmark_size=0, max_minutes=1,
                      validation_controls=("deleted", "shuffled"))
        config = dict(experiment="mixed", source="tiny", revision=None)

        def start(root):
            model, encoder = tiny()
            return Run(root, config, suite, arm, model.adapter.unload(), encoder, None)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            prepare(root, suite, config)
            run = start(root)
            with patch("experiment.runner.perf_counter", side_effect=lambda: run.progress.update * 25):
                self.assertEqual(run.fit(float("inf"), lambda: run.progress.update == 1), "paused")
            resumed = start(root)
            self.assertTrue(resumed.progress.pending_validation)
            self.assertEqual(resumed.progress.elapsed, 25)
            with patch("experiment.runner.perf_counter", side_effect=lambda: 900 + resumed.progress.update * 35):
                self.assertEqual(resumed.fit(float("inf")), "timed_out")
            self.assertEqual(resumed.progress.update, 2)
            self.assertEqual(resumed.progress.elapsed, 60)
            self.assertTrue((resumed.path / "preview" / "feedback.safetensors").exists())
            self.assertTrue((resumed.path / "export" / "feedback.safetensors").exists())
            metrics = [json.loads(line) for line in (resumed.path / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["condition"] for r in metrics if r["split"] == "validation"],
                             ["normal", "deleted", "shuffled"])

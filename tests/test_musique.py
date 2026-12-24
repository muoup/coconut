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
from model.lfm3 import load_export
from reasoning.coconut import teacher_state, training_loss
from reasoning.feedback import Feedback
from reasoning.layout import Layout
from tasks.musique import MuSiQue
from tasks.task import Example, Step, splits
from training.checkpoint import snapshot
from training.trainer import Trainer


def records(split, revision, rng):
    for i, bridge in enumerate(["York", "Old York", "Ada", "Bob", "Jon", "Al", "Jan", "Pat", "Mary"]):
        yield dict(id=i, question=f"{split} question {i}", answerable=True, answer="York",
                   answer_aliases=["Old York"], question_decomposition=[
                       dict(question="Who?", answer=bridge), dict(question="#1 lives where?", answer="York")],
                   paragraphs=[dict(is_supporting=True, title=t, paragraph_text=t) for t in ["One", "Two"]]
                   + [dict(is_supporting=False, title="Other", paragraph_text="Distractor")])


class MuSiQueTests(unittest.TestCase):
    @patch("tasks.musique.rows", records)
    def test_splits_and_answer_filter(self):
        _, encoder = tiny()
        task = MuSiQue()
        sizes = dict(validation=2, test=2, train=3)
        data = splits(task, 42, encoder=encoder, limit=6, **sizes)
        examples = [Example.load(row) for rows in data.values() for row in rows]
        self.assertEqual(len({e.key for e in examples}), 7)
        self.assertEqual(examples[0].steps[0].state, "Ada")
        expanded = next(MuSiQue(full_trace=True).examples("dev", 42, encoder, 6))
        self.assertEqual([s.text for s in expanded.steps], [" Who?", " Ada", " Ada lives where?"])
        self.assertIn("dev question", examples[0].prompt)
        self.assertIn("train question", examples[-1].prompt)
        self.assertNotIn("Distractor", examples[-1].prompt)
        self.assertTrue(task.score(examples[-1], "The OLD York.")["correct"])
        with self.assertRaises(ValueError):
            splits(task, 42, encoder=encoder, limit=4, **sizes)
        with self.assertRaises(ValueError):
            splits(MuSiQue(max_prompt=10), 42, encoder=encoder, limit=6, **sizes)

    def test_teacher_stops_before_answer_and_alignment_is_causal(self):
        model, encoder = tiny()
        examples = [Example("a", "York", (Step(" Bob"),)), Example("abc", "Bath", (Step(" M"),))]
        batch = encoder.batch(examples, Layout(3), distill=True)
        self.assertEqual(batch["teacher_ids"][0].tolist(), encoder.prompt("a") + encoder.tokens(" Bob</think>"))
        target = teacher_state(model, batch)
        self.assertFalse(target.requires_grad)
        for i, example in enumerate(examples):
            single = encoder.batch([example], Layout(3), distill=True)
            torch.testing.assert_close(teacher_state(model, single)[0], target[i], atol=1e-5, rtol=1e-5)
        step = training_loss(model, batch, 10)
        batch["input_ids"][batch["labels"].ne(-100)] = 7
        changed = training_loss(model, batch, 10, cached=False).alignment
        torch.testing.assert_close(changed, step.alignment, atol=1e-5, rtol=1e-5)
        self.assertTrue(step.alignment.requires_grad)
        self.assertGreater(step.ce.item(), 0)

    def test_gate_and_accumulation(self):
        model, encoder = tiny()
        model.feedback = Feedback(0.5, 32)
        x = torch.randn(3, 32)
        expected = 0.5 * (x.norm(dim=-1) / 0.5).pow(0.15)
        torch.testing.assert_close(model.feedback(x).norm(dim=-1), expected)
        other = deepcopy(model)
        examples = [Example("abc", s, (Step(" Rob"),)) for s in ["a", "bc", "abcdef"]]
        def batch(rows):
            return encoder.batch(rows, Layout(3), distill=True)
        full = Trainer(model, 1e-4, gate_lr=1e-3, alignment_weight=0.7).step([batch(examples)])
        parts = [batch(examples[:1]), batch(examples[1:])]
        split = Trainer(other, 1e-4, gate_lr=1e-3, alignment_weight=0.7).step(parts)
        self.assertAlmostEqual(full["loss"], full["answer_ce"] + 0.7 * full["alignment_loss"], places=5)
        self.assertAlmostEqual(full["loss"], split["loss"], places=5)
        self.assertGreater(full["gate_grad_norm"], 0)
        torch.testing.assert_close(model.feedback.gate.weight.grad, other.feedback.gate.weight.grad,
                                   atol=2e-6, rtol=1e-4)

    @patch("tasks.musique.rows", records)
    def test_resume_and_preview_export(self):
        arm = Arm("learned", (Stage("smoke", Layout(3), 2),), gate_lr=1e-3, alignment_weight=1)
        suite = Suite(MuSiQue(), (arm,), train_size=4, validation_size=2, test_size=2, rank=4,
                      interval=2, accumulation=1, benchmark_size=0, preview_controls=("deleted", "shuffled"))
        config = dict(experiment="musique", source="tiny", revision=None)
        def start(root):
            model, encoder = tiny()
            return Run(root, config, suite, arm, model.adapter.unload(), encoder, None)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, encoder = tiny()
            for name in ("full", "partial"):
                prepare(root / name, suite, config, encoder)
            full = start(root / "full")
            full.fit(float("inf"))
            partial = start(root / "partial")
            with patch("experiment.runner.perf_counter", side_effect=[0, 0, 0, 2]):
                self.assertEqual(partial.fit(1), "paused")
            path = partial.path
            metrics = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([m["condition"] for m in metrics[1:]], ["normal", "deleted", "shuffled"])
            self.assertGreater(metrics[1]["teacher_nll"], 0)
            self.assertNotIn("teacher_nll", metrics[2])
            base, encoder = tiny()
            with patch("model.lfm3.load_base", return_value=(base.adapter.unload(), encoder, None)):
                exported, _, layout, settings = load_export(path / "preview", "cpu")
            self.assertEqual((settings["update"], layout), (1, Layout(3)))
            torch.testing.assert_close(exported.feedback.state_dict(), partial.model.feedback.state_dict())
            resumed = start(root / "partial")
            resumed.fit(float("inf"))
            torch.testing.assert_close(snapshot(full.model), snapshot(resumed.model), atol=0, rtol=0)

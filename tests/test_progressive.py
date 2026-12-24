import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from evaluation.continuation import evaluate_continuations
from experiment.config import Arm, Stage, Suite
from experiment.metrics import prepare
from experiment.runner import Run
from experiments.progressive import stages
from helpers import tiny
from reasoning.continuation import Prefix, continuation_batch, continuations
from reasoning.feedback import Feedback
from reasoning.layout import IGNORE, LATENT, Layout
from tasks.openthink import reasoning_steps
from tasks.task import Example, Step
from tasks.traversal import Traversal
from training.checkpoint import snapshot
from training.trainer import Trainer


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        self.model, self.encoder = tiny()
        self.layout = Layout(compression=2, max_slots=8)
        self.examples = [
            Example("p", "y", (Step(" abc"), Step(" def"), Step(" g"))),
            Example("longer", "xyz", (Step(" ab"), Step(" cdef"), Step(" g"))),
        ]

    def test_steps_and_masking(self):
        trace = "1. Start at 1.5.\n2. Add 1, so we get 2.5.\nFinal answer: 2.5"
        steps = reasoning_steps(trace, "2.5")
        self.assertEqual([s.text for s in steps], [" Start at 1.5.", " Add 1,", " so we get 2.5."])
        self.assertFalse(reasoning_steps("No footer.", "2.5"))
        self.assertFalse(reasoning_steps("Start. 2.5\nFinal answer: 2.5", "2.5"))
        prefix = Prefix(0.2, 0.4, 2)
        plans = continuations(self.examples, self.encoder, self.layout, prefix, seed=42)
        batch = continuation_batch(self.encoder, plans)
        self.assertEqual([p.slots for p in plans], [2, 2])
        self.assertNotIn("teacher_ids", batch)
        for i, example in enumerate(self.examples):
            suffix = "".join(s.text for s in example.steps[1:]) + "</think>"
            written = self.encoder.tokens(suffix)
            answer = self.encoder.answer(example)
            labels = batch["labels"][i]
            self.assertEqual(labels[batch["written_mask"][i]].tolist(), written)
            self.assertEqual(labels[labels.ne(IGNORE)].tolist(), written + answer)
            ids = self.encoder.prompt(example.prompt) + [LATENT, LATENT] + written + answer
            self.assertEqual(batch["input_ids"][i, :len(ids)].tolist(), ids)
        with self.assertRaises(ValueError):
            continuations([Example("p", "a", (Step("one"),))], self.encoder, self.layout, prefix)

    def test_hidden_prefix_grows_with_stage_and_uses_removed_tokens(self):
        examples = [Example(str(n), "x", tuple(Step(" t") for _ in range(n))) for n in range(2, 30)]
        previous = [0] * len(examples)
        for stage in stages[:-1]:
            plans = continuations(examples, self.encoder, self.layout, stage.prefix, seed=42)
            for example, plan, old in zip(examples, plans, previous, strict=True):
                self.assertGreaterEqual(plan.hidden_tokens, old)
                self.assertTrue(plan.example.steps)
                self.assertEqual(plan.hidden_tokens, 2 * (len(example.steps) - len(plan.example.steps)))
                self.assertEqual(plan.slots, min(self.layout.max_slots, plan.hidden_tokens // 2))
            previous = [p.hidden_tokens for p in plans]

    def test_separate_loss_means_across_microbatches_and_stop_head(self):
        model = self.model
        model.feedback = Feedback(0.5, 32, halting=True, rms_features=True)
        plans = continuations(self.examples, self.encoder, self.layout, Prefix(0.25, 0.25, 2))
        batch = continuation_batch(self.encoder, plans)
        trainer = Trainer(model, 1e-4, gate_lr=1e-4, stop_weight=0.2, stop_lr=3e-4)
        other = deepcopy(model)
        metrics = trainer.step([batch])
        split = Trainer(other, 1e-4, gate_lr=1e-4, stop_weight=0.2, stop_lr=3e-4)
        parts = split.step([continuation_batch(self.encoder, [p]) for p in plans])
        for key in ("loss", "answer_ce", "written_ce"):
            self.assertAlmostEqual(metrics[key], parts[key], places=5)
        self.assertAlmostEqual(metrics["loss"], metrics["answer_ce"] + metrics["written_ce"], places=5)
        self.assertEqual(metrics["targets"], 6)
        self.assertGreater(metrics["gate_grad_norm"], 0)
        self.assertNotIn("stop_loss", metrics)
        self.assertIsNone(model.feedback.stopper.weight.grad)
        for a, b in zip(trainer.adapter_params, split.adapter_params, strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=1e-4)
        final = self.encoder.batch(self.examples, self.layout)
        metrics = trainer.step([final])
        self.assertEqual(metrics["hidden_fraction"], 1.0)
        self.assertGreater(metrics["stop_grad_norm"], 0)
        self.assertNotIn("written_ce", metrics)
        self.assertAlmostEqual(metrics["loss"], metrics["answer_ce"] + 0.2 * metrics["stop_loss"], places=5)

    def test_continuation_probe_matches_single_full_prefix(self):
        model = self.model
        model.feedback = Feedback(0.5, 32, halting=True)
        example = Example("third", "ans", (Step(" a"), Step(" b")))
        examples = self.examples + [example]
        stage = Stage("early", self.layout, 1, prefix=Prefix(0.2, 0.3, 2), metric="recovery")
        probe = evaluate_continuations(model, self.encoder, examples, stage, 2, controls=True)
        name, metrics, rows = next(probe)
        self.assertEqual(name, "continuation")
        self.assertNotIn("accuracy", metrics)
        self.assertEqual([r["latent_slots"] for r in rows], [2, 2, 1])
        for row, plan in zip(rows, continuations(examples, self.encoder, self.layout, stage.prefix), strict=True):
            batch = continuation_batch(self.encoder, [plan])
            ids = batch["input_ids"]
            embeddings = model.embed(ids.clamp_min(0))
            for col in ids.eq(LATENT).nonzero(as_tuple=True)[1]:
                hidden = model.backbone(inputs_embeds=embeddings[:, :col], use_cache=False).last_hidden_state
                embeddings[:, col] = model.feedback(hidden[:, -1])
            hidden = model.backbone(inputs_embeds=embeddings, use_cache=False).last_hidden_state
            cols = batch["written_mask"].nonzero(as_tuple=True)[1]
            logits = model.project(hidden[0, cols - 1])
            loss = F.cross_entropy(logits.float(), ids[0, cols])
            self.assertAlmostEqual(loss.item(), row["written_ce"], places=5)
        name, metrics, rows = next(probe)
        self.assertEqual(name, "continuation_shuffled")
        self.assertEqual(metrics["shuffle_coverage"], 2 / 3)
        self.assertEqual([r["donor"] for r in rows], [1, 0, None])

    def test_stages_and_exact_resume(self):
        schedule = tuple(replace(s, layout=self.layout, updates=2,
                                 prefix=replace(s.prefix, preview_slots=min(3, s.prefix.preview_slots))
                                 if s.prefix else None) for s in stages)
        arm = Arm("learned", schedule, gate_lr=1e-4, stop_weight=0.2, stop_lr=3e-4, rms_features=True)
        suite = Suite(Traversal(), (arm,), train_size=8, validation_size=2, test_size=2,
                      rank=4, accumulation=1, interval=2, warmup=2, lora_dropout=0.05, limit=3,
                      validation_controls=("shuffled", "oracle"), max_minutes=180, benchmark_size=0)
        config = dict(experiment="progressive", source="tiny", revision=None)

        def start(root):
            model, enc = tiny()
            return Run(root, config, suite, arm, model.adapter.unload(), enc, None)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("baseline", "pause"):
                prepare(root / name, suite, config)
            baseline = start(root / "baseline")
            baseline.fit(float("inf"))
            paused = start(root / "pause")
            self.assertEqual(paused.fit(float("inf"), lambda: paused.progress.update == 5), "paused")
            resumed = start(root / "pause")
            self.assertEqual(resumed.fit(float("inf")), "complete")
            self.assertEqual(resumed.progress.update, 10)
            torch.testing.assert_close(snapshot(resumed.model), snapshot(baseline.model), rtol=0, atol=0)
            self.assertEqual((baseline.path / "predictions.jsonl").read_bytes(),
                             (resumed.path / "predictions.jsonl").read_bytes())
            for stage in schedule:
                saved = json.loads((resumed.path / stage.name / "reasoning.json").read_text())
                self.assertEqual(Layout(**saved["layout"]), stage.inference_layout)
            metrics = [json.loads(s) for s in (resumed.path / "metrics.jsonl").read_text().splitlines()]
            for row in metrics:
                if row["split"] == "train":
                    self.assertEqual("stop_loss" in row, row["stage"] == "full")
                    self.assertEqual("written_ce" in row, row["stage"] != "full")
                    self.assertNotIn("kl_loss", row)
                    self.assertNotIn("teacher_ce", row)

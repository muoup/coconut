import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from evaluation.evaluate import answer_nll, evaluate
from evaluation.interventions import interventions
from experiment.config import Arm, Stage, Suite
from experiment.metrics import prepare
from experiment.runner import Run
from helpers import tiny
from model.inference import generate
from model.lfm3 import load_export, load_feedback
from reasoning.coconut import diagnostics, teacher_logits, training_loss
from reasoning.feedback import Feedback
from reasoning.layout import Layout
from tasks.mixture import Mixture
from tasks.openthink import OpenThink, hint
from tasks.task import Example, Step, splits
from tasks.traversal import Traversal
from training.checkpoint import snapshot
from training.curriculum import Sampler
from training.trainer import Trainer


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

    def test_bounded_gate_and_separate_clipping(self):
        model, encoder = tiny()
        feedback = Feedback(0.5, 32, max_gate=0.4, halting=True)
        x = torch.randn(4, 32)
        direction = torch.nn.functional.normalize(x, dim=-1)
        torch.testing.assert_close(feedback.mixing(direction), torch.full((4, 1), 0.15))
        with torch.no_grad():
            feedback.gate.bias.fill_(20.0)
        self.assertLessEqual(feedback.mixing(direction).max().item(), 0.4 + 1e-6)
        self.assertEqual(feedback.stop_logit(x).shape, (4,))
        model.feedback = Feedback(0.5, 32, max_gate=0.4, halting=True)
        batch = encoder.batch([Example("abc", "d", (Step("1234"),))], Layout(2), distill="kl")
        trainer = Trainer(model, 1e-4, gate_lr=1e-3, kl_weight=0.5, stop_weight=0.2)
        metrics = trainer.step([batch])
        self.assertGreater(metrics["grad_norm"], 0)
        self.assertLessEqual(metrics["gate_mean"], 0.4)

    def test_adaptive_layout_bucketing_and_sampler_resume(self):
        _, encoder = tiny()
        layout = Layout(compression=2, min_slots=1, max_slots=64)
        examples = [
            Example(f"p{i}", "a", (Step("x" * length),))
            for i, length in enumerate([1, 2, 3, 4, 5, 6, 9, 10])
        ]
        counts = [layout.target_slots(e, encoder) for e in examples]
        self.assertEqual(counts, [1, 1, 2, 2, 3, 3, 5, 5])
        bucket = lambda e: layout.target_slots(e, encoder)
        first = Sampler(examples, 7, bucket=bucket)
        drawn = []
        for step in range(4):
            batch = first.draw(2)
            self.assertEqual(len({bucket(e) for e in batch}), 1)
            drawn.extend(e.prompt for e in batch)
            if step == 1:
                state = deepcopy(first.state_dict())
        self.assertEqual(sorted(drawn), sorted(e.prompt for e in examples))
        resumed = Sampler(examples, 99, bucket=bucket)
        resumed.restore(state)
        reference = Sampler(examples, 7, bucket=bucket)
        reference.draw(2)
        reference.draw(2)
        self.assertEqual([e.prompt for e in resumed.draw(2)], [e.prompt for e in reference.draw(2)])

    def test_frozen_kl_and_stop_loss_accumulation(self):
        model, encoder = tiny()
        model.feedback = Feedback(0.5, 32, max_gate=0.4, halting=True)
        for p in model.adapter.parameters():
            if p.requires_grad:
                torch.nn.init.normal_(p, std=0.05)
        layout = Layout(compression=2, min_slots=1, max_slots=16)
        examples = [Example("abc", s, (Step("123456"),)) for s in ["a", "bc", "defg"]]
        batch = encoder.batch(examples, layout, distill="kl")
        before = teacher_logits(model, batch)
        with torch.no_grad():
            for p in model.adapter.parameters():
                if p.requires_grad:
                    p.mul_(3.0)
        after = teacher_logits(model, batch)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        other = deepcopy(model)
        full = Trainer(model, 1e-4, gate_lr=1e-3, kl_weight=0.5, kl_temperature=2.0,
                       stop_weight=0.2).step([encoder.batch(examples, layout, distill="kl")])
        parts = [encoder.batch(examples[:1], layout, distill="kl"),
                 encoder.batch(examples[1:], layout, distill="kl")]
        split = Trainer(other, 1e-4, gate_lr=1e-3, kl_weight=0.5, kl_temperature=2.0,
                        stop_weight=0.2).step(parts)
        self.assertAlmostEqual(full["loss"],
                               full["answer_ce"] + 0.5 * full["kl_loss"] + 0.2 * full["stop_loss"], places=5)
        self.assertAlmostEqual(full["loss"], split["loss"], places=5)
        torch.testing.assert_close(model.feedback.stopper.weight.grad,
                                   other.feedback.stopper.weight.grad, atol=2e-6, rtol=1e-4)

    def test_adaptive_halting_inference_controls_and_resume(self):
        model, encoder = tiny()
        model.feedback = Feedback(0.5, 32, max_gate=0.4, halting=True)
        with torch.no_grad():
            model.feedback.stopper.bias.fill_(2.0)
        layout = Layout(compression=2, min_slots=1, max_slots=5)
        examples = [
            Example("short", "a", (Step("12"),), {"source": "s1"}),
            Example("much longer prompt", "bc", (Step("123456"),), {"source": "s1"}),
        ]
        cached = generate(model, encoder, [e.prompt for e in examples], layout, 4, cached=True)
        uncached = generate(model, encoder, [e.prompt for e in examples], layout, 4, cached=False)
        self.assertEqual(cached.tokens, uncached.tokens)
        self.assertEqual([len(s) for s in cached.states], [1, 1])
        for a, b in zip(cached.states, uncached.states, strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        with torch.no_grad():
            model.feedback.stopper.bias.fill_(-5.0)
        long_gen = generate(model, encoder, [e.prompt for e in examples], layout, 4, cached=True)
        self.assertEqual([len(s) for s in long_gen.states], [5, 5])
        mixed_states = [cached.states[0], long_gen.states[1]]
        losses = answer_nll(model, encoder, examples, layout, mixed_states)
        for i, ex in enumerate(examples):
            single = answer_nll(model, encoder, [ex], layout, [mixed_states[i]])
            self.assertAlmostEqual(losses[i], single[0], places=4)
        diag = diagnostics(mixed_states)
        self.assertEqual((diag["min_latent_slots"], diag["max_latent_slots"]), (1, 5))
        controls = dict((name, (plan, change))
                        for name, plan, change, _ in interventions(Traversal(), examples, layout, mixed_states))
        self.assertEqual([len(s) for s in controls["shuffled"][1]], [1, 5])

        arm = Arm("learned", (Stage("mixed", Layout(compression=2, min_slots=1, max_slots=4), 4),),
                  gate_lr=1e-4, max_gate=0.4, kl_weight=0.1, teacher_ce_weight=0.3, stop_weight=0.2,
                  stop_lr=3e-4, rms_features=True)
        suite = Suite(Traversal(), (arm,), train_size=8, validation_size=2, test_size=2, rank=4,
                      lora_dropout=0.0, warmup=2, interval=2, accumulation=2, benchmark_size=0,
                      validation_controls=("deleted", "shuffled"))
        config = dict(experiment="mixed", source="tiny", revision=None)

        def start(root):
            m, enc = tiny()
            return Run(root, config, suite, arm, m.adapter.unload(), enc, None)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("full", "paused"):
                prepare(root / name, suite, config)
            full_run = start(root / "full")
            full_run.fit(float("inf"))
            paused = start(root / "paused")
            with patch("experiment.runner.perf_counter", side_effect=lambda: paused.progress.update // 2):
                self.assertEqual(paused.fit(1), "paused")
            resumed = start(root / "paused")
            self.assertEqual(resumed.fit(float("inf")), "complete")
            for key, value in snapshot(full_run.model).items():
                torch.testing.assert_close(snapshot(resumed.model)[key], value, rtol=0, atol=0)
            base, enc = tiny()
            with patch("model.lfm3.load_base", return_value=(base.adapter.unload(), enc, None)):
                exported, _, exp_layout, settings = load_export(resumed.path / "export", "cpu")
            self.assertTrue(settings["halting"])
            self.assertEqual(settings["max_gate"], 0.4)
            self.assertTrue(exp_layout.adaptive)
            self.assertIsNotNone(exported.feedback.stopper)
            self.assertTrue(exported.feedback.rms_features)
            rescaled = load_feedback(resumed.path / "export", settings, exported, rms_features=False)
            self.assertEqual(settings["answer_prefix"], "")
            probe = torch.randn(3, 32)
            self.assertEqual(exported.feedback.feature_scale, 32 ** 0.5)
            with torch.no_grad():
                expected = exported.feedback.stopper(torch.nn.functional.normalize(probe) * 32 ** 0.5)
                torch.testing.assert_close(exported.feedback.stop_logit(probe), expected.squeeze(-1))
                torch.testing.assert_close(rescaled.stop_logit(probe), exported.feedback.stop_logit(probe))
                torch.testing.assert_close(rescaled(probe), exported.feedback(probe))

    def test_latent_grad_clip_and_short_stage_curriculum(self):
        model, encoder = tiny()
        model.feedback = Feedback(0.5, 32, max_gate=0.4, halting=True, latent_grad_clip=0.01)
        batch = encoder.batch([Example("abc", "d", (Step("12345678"),))], Layout(6), distill="kl")
        step = training_loss(model, batch, 2, diagnose=True)
        step.ce.backward()
        self.assertGreater(max(step.unclipped_norms).item(), 0.01)
        for thought in step.thoughts:
            self.assertLessEqual(thought.grad.float().norm(dim=-1).max().item(), 0.01 + 1e-5)

        unclipped = deepcopy(model)
        unclipped.feedback.latent_grad_clip = None
        batch2 = encoder.batch([Example("abc", "d", (Step("1234"),))], Layout(2), distill="kl")
        trainer = Trainer(unclipped, 1e-4, gate_lr=1e-3, kl_weight=0.5, stop_weight=0.2)
        metrics = trainer.step([batch2])
        self.assertGreater(metrics["stop_grad_norm"], 0)

        layout = Layout(compression=2, min_slots=1, max_slots=8)
        stages = (
            Stage("short", layout, updates=2, max_target_slots=3),
            Stage("mixed", layout, updates=2),
        )
        arm = Arm("learned", stages, gate_lr=1e-4, max_gate=0.4, latent_grad_clip=1.0,
                  kl_weight=0.5, stop_weight=0.2)
        suite = Suite(Traversal(), (arm,), train_size=8, validation_size=2, test_size=2, rank=4,
                      warmup=1, interval=2, accumulation=1, benchmark_size=0)
        config = dict(experiment="mixed", source="tiny", revision=None)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prepare(root, suite, config)
            rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
            for i, row in enumerate(rows):
                if i < 4:
                    row["steps"] = [dict(text=" " + "x" * 10, state="x")]
            (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            m, enc = tiny()
            run = Run(root, config, suite, arm, m.adapter.unload(), enc, None)
            self.assertEqual(len(run.sampler.examples), 4)
            self.assertTrue(all(layout.target_slots(e, enc) <= 3 for e in run.sampler.examples))
            self.assertEqual(run.fit(float("inf")), "complete")
            self.assertEqual(len(run.sampler.examples), 8)
            for name, cap in (("short", 3), ("mixed", 8)):
                settings = json.loads((run.path / name / "reasoning.json").read_text())
                self.assertEqual(settings["layout"]["max_slots"], cap)

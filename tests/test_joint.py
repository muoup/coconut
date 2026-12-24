import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.nn import functional as F

from evaluation.evaluate import evaluate
from helpers import tiny
from model.inference import generate
from reasoning.coconut import teacher_logits, training_loss
from reasoning.feedback import Feedback
from reasoning.layout import IGNORE, Layout
from tasks.mixture import Mixture
from tasks.openthink import OpenThink
from tasks.task import Example, Step
from training.trainer import Trainer


class JointTests(unittest.TestCase):
    def setUp(self):
        self.model, self.encoder = tiny()
        self.model.feedback = Feedback(0.5, 32, halting=True, rms_features=True)
        self.layout = Layout(compression=2, max_slots=4)
        self.examples = [Example(prompt, answer, (Step("abcd"),), {"source": "a"})
                         for prompt, answer in [("one", "x"), ("longer prompt", "xyz"), ("three", "ab")]]

    def test_shared_teacher_gradient_and_detached_kl(self):
        model = self.model
        for param in model.adapter.parameters():
            if param.requires_grad:
                torch.nn.init.normal_(param, std=0.02)
        other = deepcopy(model)
        batch = self.encoder.batch(self.examples, self.layout, distill="kl")
        labels = batch["labels"]
        hints = batch["teacher_labels"]
        expected = labels[labels.ne(IGNORE)]
        self.assertEqual(expected.tolist(), hints[hints.ne(IGNORE)].tolist())
        self.assertEqual(expected.tolist(), [t for e in self.examples for t in self.encoder.answer(e)])
        scores = teacher_logits(model, batch, trainable=True)
        self.assertFalse(torch.allclose(scores, teacher_logits(model, batch)))
        scores.retain_grad()
        reference = F.cross_entropy(scores, expected)
        teacher_grad = torch.autograd.grad(0.3 * reference, scores, retain_graph=True)[0]
        scores.grad = None
        step = training_loss(model, batch, len(expected), teacher_scores=scores)
        loss = step.ce + 0.3 * reference + 0.1 * step.kl + 0.2 * step.stop.mean()
        loss.backward()
        torch.testing.assert_close(scores.grad, teacher_grad)
        params = [p for p in model.adapter.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        trainer = Trainer(other, 1e-4, gate_lr=1e-4, stop_lr=3e-4, teacher_ce_weight=0.3,
                          kl_weight=0.1, stop_weight=0.2)
        parts = [self.encoder.batch(group, self.layout, distill="kl")
                 for group in (self.examples[:1], self.examples[1:])]
        metrics = trainer.step(parts)
        self.assertAlmostEqual(metrics["teacher_ce"], reference.item(), places=5)
        self.assertAlmostEqual(metrics["loss"], loss.item(), places=5)
        self.assertAlmostEqual(metrics["stop_final"], metrics["stop_early"], places=6)
        self.assertEqual(trainer.optimizer.param_groups[-1]["lr"], 3e-4)
        for actual, wanted in zip(trainer.adapter_params, params, strict=True):
            torch.testing.assert_close(actual.grad, wanted.grad, atol=2e-6, rtol=1e-4)

    def test_forced_lengths_recompute_states_and_bypass_halting(self):
        prompts = [e.prompt for e in self.examples]
        lengths = [1, 4, 2]
        with patch.object(self.model.feedback, "stop_logit", side_effect=AssertionError):
            result = generate(self.model, self.encoder, prompts, self.layout, 3, forced_slots=lengths)
        for i, length in enumerate(lengths):
            single = generate(self.model, self.encoder, [prompts[i]], Layout(length), 3, cached=False)
            self.assertEqual(result.tokens[i], single.tokens[0])
            torch.testing.assert_close(result.states[i], single.states[0], atol=2e-5, rtol=2e-5)
        for invalid in ([1], [1, 1, 5], [0, 2, 2]):
            with self.assertRaises(ValueError):
                generate(self.model, self.encoder, prompts, self.layout, 3, forced_slots=invalid)

    def test_oracle_and_shuffle_match_length_and_source(self):
        examples = self.examples[:2] + [
            Example("other", "y", (Step("123"),), {"source": "b"}),
            Example("long", "z", (Step("123456789"),), {"source": "a"}),
        ]
        task = Mixture({"a": (OpenThink(), 1), "b": (OpenThink(), 1)})
        results = evaluate(self.model, self.encoder, task, examples, self.layout, 3, 2,
                           controls=("deleted", "shuffled", "oracle", "oracle_shuffled"), teacher=True)
        records = {name: (metrics, rows) for name, metrics, rows in results}
        self.assertEqual(list(records), ["normal", "deleted", "shuffled", "oracle", "oracle_shuffled"])
        normal, rows = records["normal"]
        self.assertEqual(normal["at_cap"], 1)
        self.assertEqual(normal["slot_mae"], 1.5)
        self.assertEqual(normal["target_clipped"], 0.25)
        self.assertEqual(normal["b_target_slots"], 2)
        self.assertIn("teacher_nll", normal)
        self.assertEqual(records["oracle"][0]["slot_mae"], 0)
        metrics, changed = records["oracle_shuffled"]
        self.assertEqual([r["latent_slots"] for r in changed], [2, 2, 2, 4])
        self.assertEqual([r["donor"] for r in changed], [1, 0, None, None])
        self.assertEqual(metrics["shuffle_coverage"], 0.5)
        oracle = records["oracle"][1]
        delta = sum(changed[i]["answer_nll"] - oracle[i]["answer_nll"] for i in (0, 1)) / 2
        self.assertAlmostEqual(metrics["shuffle_nll_increase"], delta)

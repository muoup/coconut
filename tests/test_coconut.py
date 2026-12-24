import unittest

import torch

from helpers import tiny
from reasoning.coconut import training_loss
from reasoning.feedback import Feedback
from reasoning.layout import Layout
from tasks.task import Example, Step


class CoconutTests(unittest.TestCase):
    def setUp(self):
        self.model, self.encoder = tiny()
        self.examples = [
            Example("A", "-42", (Step("a"), Step("b"))),
            Example("Longer", "19", (Step("e"), Step("f"))),
        ]

    def assert_gradient(self, actual, expected):
        error = (actual - expected).norm()
        self.assertLess(error, 2e-6 + 1e-4 * expected.norm())

    def test_cached_loss_and_gradients_match_full_prefix(self):
        model = self.model
        params = [p for p in model.adapter.parameters() if p.requires_grad]
        for p in params:
            torch.nn.init.normal_(p, std=0.025)
        model.adapter.double()
        for layout in (Layout(1, 1), Layout(4), Layout(16)):
            for scale in (None, 0.75):
                model.feedback = Feedback(scale)
                batch = self.encoder.batch(self.examples, layout)
                model.adapter.zero_grad(set_to_none=True)
                targets = batch["labels"].ne(-100).sum().item()
                full = training_loss(model, batch, targets, cached=False, diagnose=True)
                full.ce.backward()
                gradients = [p.grad for p in params]
                model.adapter.zero_grad(set_to_none=True)
                cached = training_loss(model, batch, targets, diagnose=True)
                cached.ce.backward()
                torch.testing.assert_close(cached.ce, full.ce)
                for h, state in zip(full.thoughts, cached.thoughts, strict=True):
                    torch.testing.assert_close(state, h, atol=2e-5, rtol=2e-5)
                    self.assert_gradient(state.grad, h.grad)
                for p, grad in zip(params, gradients):
                    self.assert_gradient(p.grad, grad)

    def test_cached_forward_only_visits_new_positions(self):
        widths = []

        def record(module, args, kwargs):
            widths.append(kwargs["inputs_embeds"].size(1))

        batch = self.encoder.batch(self.examples[:1], Layout(4))
        with self.model.backbone.register_forward_pre_hook(record, with_kwargs=True):
            training_loss(self.model, batch, 1)
        self.assertEqual(sum(widths), batch["input_ids"].size(1))
        self.assertEqual(widths[1:-1], [1, 1, 1])

    def test_sparse_projection_matches_full_lm_loss_and_gradients(self):
        model = self.model
        batch = self.encoder.batch(self.examples, Layout(written_from=0))
        original = model.adapter(**batch, use_cache=False).loss
        original.backward()
        params = [p for p in model.adapter.parameters() if p.requires_grad]
        gradients = [p.grad for p in params]
        model.adapter.zero_grad(set_to_none=True)
        count = batch["labels"].ne(-100).sum().item()
        loss = training_loss(model, batch, count).ce
        loss.backward()
        torch.testing.assert_close(loss, original)
        for param, grad in zip(params, gradients):
            torch.testing.assert_close(param.grad, grad, atol=2e-6, rtol=1e-4)

import unittest
from random import Random

import torch

from evaluation.evaluate import score
from evaluation.interventions import interventions
from helpers import Tokenizer
from reasoning.layout import Encoder, Layout, LATENT
from tasks.arithmetic import Arithmetic
from tasks.task import Example
from tasks.traversal import Traversal


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Encoder(Tokenizer())

    def test_traversal_counterfactual_is_neither_answer(self):
        task = Traversal()
        rng = Random(12)
        examples = [task.sample(rng) for _ in range(12)]
        states = torch.randn(12, 3, 32)
        swaps = list(interventions(task, examples, Layout(3), states))
        name, _, change, targets = swaps[5]
        self.assertEqual(name, "swap-2")
        self.assertTrue(targets)
        for row, target in targets.items():
            recipient = examples[row]
            donor = examples[target["donor"]]
            links = recipient.metadata["links"]
            expected = links[links[donor.steps[1].state]]
            self.assertNotIn(expected, (recipient.answer, donor.answer))
            self.assertEqual(expected, target["counterfactual"])
            torch.testing.assert_close(change[1][row], states[target["donor"], 1])

    def test_layout_masks_forced_positions_and_supports_unannotated_answers(self):
        for layout in [Layout(), Layout(4), Layout(4, pause=True)]:
            ids, labels = self.encoder.encode(Example("free form", "a response"), layout)
            self.assertEqual(ids.eq(LATENT).sum(), layout.latents)
            self.assertEqual(labels[labels != -100].tolist(), self.encoder.tokens(" a response") + [2])
        example = Traversal().sample(Random(3))
        layout = Layout(1, 1)
        _, labels = self.encoder.encode(example, layout)
        expected = layout.trace(example) + "</think> " + example.answer
        self.assertEqual(labels[labels != -100].tolist(), self.encoder.tokens(expected) + [2])

    def test_restarted_trace_cannot_pass_recovery(self):
        task = Arithmetic()
        example = task.sample(Random(42))
        for hidden in (0, 1):
            trace = Layout(1, hidden).trace(example)
            ids = self.encoder.tokens(trace + "</think> " + example.answer)
            complete = score(task, self.encoder, example, Layout(1, 1), ids + [2])
            self.assertTrue(complete["correct"])
            self.assertEqual(complete["recovery"], hidden == 1)
            self.assertEqual(complete["trace_match"], hidden == 1)
            self.assertFalse(score(task, self.encoder, example, Layout(1, 1), ids)["correct"])

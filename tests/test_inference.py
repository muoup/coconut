import unittest

import torch

from evaluation.evaluate import answer_nll
from helpers import tiny
from model.inference import generate
from reasoning.coconut import training_loss
from reasoning.feedback import Feedback
from reasoning.layout import IGNORE, Layout
from tasks.task import Example


class InferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_training_and_decoding_agree_on_answer_loss(self):
        model, encoder = tiny()
        examples = [Example("one", "a"), Example("longer prompt", "xyz")]
        model.feedback = Feedback(1.1)
        for layout in (Layout(), Layout(3), Layout(3, pause=True)):
            output = generate(model, encoder, [e.prompt for e in examples], layout, 4)
            losses = answer_nll(model, encoder, examples, layout, output.states)
            batch = encoder.batch(examples, layout)
            count = batch["labels"].ne(IGNORE).sum().item()
            step = training_loss(model, batch, count)
            self.assertAlmostEqual(step.ce.item(), sum(losses) / count, places=5)
            if step.thoughts:
                torch.testing.assert_close(torch.stack(step.thoughts, dim=1), output.states, atol=2e-5, rtol=2e-5)

    def test_cache_and_padding(self):
        model, encoder = tiny()
        prompts = ["abc", "much longer prompt"]
        for layout in (Layout(), Layout(4), Layout(2, 2), Layout(3, pause=True)):
            for scale in (None, 1.1):
                model.feedback = Feedback(scale)
                cached = generate(model, encoder, prompts, layout, 6)
                reference = generate(model, encoder, prompts, layout, 6, cached=False)
                self.assertEqual(cached.tokens, reference.tokens)
                torch.testing.assert_close(cached.states, reference.states, atol=2e-5, rtol=2e-5)
                self.assertLess(cached.positions, reference.positions)
                for i, prompt in enumerate(prompts):
                    single = generate(model, encoder, [prompt], layout, 6, cached=False)
                    self.assertEqual(cached.tokens[i], single.tokens[0])
                    if layout.latents:
                        torch.testing.assert_close(cached.states[i], single.states[0], atol=2e-5, rtol=2e-5)

    def test_swaps_recompute_descendants(self):
        model, encoder = tiny()
        prompts = ["abc", "xyz"]
        normal = generate(model, encoder, prompts, Layout(3), 4)
        donor = normal.states[:, 1].flip(0)
        changed = generate(model, encoder, prompts, Layout(3), 4, replacements={1: donor})
        torch.testing.assert_close(normal.states[:, 0], changed.states[:, 0])
        torch.testing.assert_close(changed.states[:, 1], donor)
        self.assertFalse(torch.allclose(normal.states[:, 2], changed.states[:, 2]))

    @torch.inference_mode()
    def test_answer_probability_matches_single(self):
        model, encoder = tiny()
        examples = [Example("abc", "12"), Example("longer", "9")]
        layout = Layout(3)
        states = generate(model, encoder, [e.prompt for e in examples], layout, 3).states
        losses = answer_nll(model, encoder, examples, layout, states)
        for i, e in enumerate(examples):
            single = answer_nll(model, encoder, [e], layout, states[i:i + 1])
            self.assertAlmostEqual(losses[i], single[0], places=4)

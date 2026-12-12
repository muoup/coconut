import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from data.arithmetic import ArithmeticStep, Example, split
from data.dataset import LATENT, weighted_batch
from infer import checkpoint
from model.gate import gate_predictions, numeric_answer
from test_coconut import CharacterTokenizer
from training.gated import fit_gated


class GatedTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.tokenizer.pad_token_id = 0
        self.example = Example.from_steps([
            ArithmeticStep(12, "+", 18), ArithmeticStep(30, "-", 1031),
            ArithmeticStep(-1001, "+", 4), ArithmeticStep(-997, "-", 3),
        ])

    def test_loss_weights_follow_complete_numbers_after_hidden_blocks(self):
        for hidden, numbers in [((1,), "-1001"), ((1, 3), "-1001-1000"), ((0, 1, 2, 3), "-1000")]:
            batch = weighted_batch(self.tokenizer, [self.example], hidden, 4, 0.7)
            ids, labels, weights = (batch[key][0] for key in ("input_ids", "labels", "loss_weights"))
            self.assertEqual(ids.eq(LATENT).sum(), 4 * len(hidden))
            self.assertTrue(labels[:ids.eq(LATENT).nonzero()[0].item()].eq(-100).all())
            self.assertTrue(weights[labels == -100].eq(0).all())
            self.assertAlmostEqual(weights.sum().item(), 1.0, places=6)
            mask = torch.isclose(weights, torch.tensor(0.7 / len(numbers)))
            self.assertEqual(labels[mask].tolist(), list(map(ord, numbers)))
            self.assertAlmostEqual(weights[~mask].sum().item(), 0.3, places=6)

    def test_only_valid_numeric_formatting_is_accepted(self):
        self.assertEqual(numeric_answer(" -1,234 "), -1234)
        self.assertEqual(numeric_answer("1234"), 1234)
        for text in ("12,34", "Answer: 1234", "1,234.0", "", "12 34"):
            self.assertIsNone(numeric_answer(text))

    def test_gate_uses_all_latents_and_requires_eos(self):
        model = torch.nn.Linear(1, 1)
        model.device = "cpu"
        self.tokenizer.decode = lambda ids, **kwargs: "".join(map(chr, ids))
        text = list(map(ord, "-1,000"))
        with patch("model.gate.rollout", return_value=[torch.zeros(2, 1)] * 16) as rollout, \
                patch("model.gate.prefix_embeddings") as prefix, \
                patch("model.gate.generate", return_value=[text + [2], text]):
            predictions = gate_predictions(model, self.tokenizer, [self.example] * 2, 4, 12)
        self.assertEqual(rollout.call_args.args[2], 16)
        self.assertTrue(prefix.call_args.kwargs["force_answer"])
        self.assertEqual([p["correct"] for p in predictions], [True, False])
        self.assertTrue(model.training)

    def test_gate_promotes_at_nine_and_keeps_optimizer_and_data_separate(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory), seed=42, steps=7, gate_interval=2, gate_size=10, gate_pass=9,
                batch_size=2, accumulation=2, learning_rate=1e-4, max_new_tokens=12,
                max_digits=4, max_depth=4, latents_per_step=4, placement="mixed",
                difficulty_start=2, difficulty_end=3, difficulty_epsilon=0.5, accumulator_weight=0.7,
                curriculum="gated", max_latents=16, coconut=True, model="test", training_cache=True,
            )
            model, optimizer = Mock(), object()
            results = iter((8, 9, 10, 7))
            tested = set()
            _, held = split(42, 0, 128, "medium")

            def predict(model, tokenizer, examples, count, limit):
                correct = next(results)
                prompts = {e.prompt for e in examples}
                self.assertEqual(len(prompts), 10)
                self.assertTrue(tested.isdisjoint(prompts))
                tested.update(prompts)
                return [dict(prompt=e.prompt, correct=i < correct) for i, e in enumerate(examples)]

            def run_block(model, batches, accumulation, learning_rate, **kwargs):
                self.assertIs(kwargs["optimizer"], optimizer)
                self.assertTrue(kwargs["training_cache"])
                self.assertEqual(len(list(batches)), min(2, 7 - kwargs["offset"]) * 2)

            def save(path):
                path.mkdir()
                (path / "adapter_config.json").write_text("{}")

            model.save_pretrained.side_effect = save
            with patch("training.gated.train", side_effect=run_block), \
                    patch("training.gated.gate_predictions", side_effect=predict):
                fit_gated(model, self.tokenizer, held, args, optimizer)
            gates = [json.loads(s) for s in (args.output / "gates.jsonl").read_text().splitlines()]
            self.assertEqual([g["update"] for g in gates], [2, 4, 6, 7])
            self.assertEqual([g["next_difficulty"] for g in gates], [2, 3, 3, 3])
            self.assertEqual([g["passed"] for g in gates], [False, True, True, False])
            schedule = [json.loads(s) for s in (args.output / "schedule.jsonl").read_text().splitlines()]
            training = {p for row in schedule for p in row["prompts"]}
            self.assertTrue(tested.isdisjoint(training))
            self.assertTrue((tested | training).isdisjoint(e.prompt for e in held))
            self.assertEqual([r["target"] for r in schedule], [2] * 8 + [3] * 6)
            self.assertEqual(checkpoint(args.output / "step-0002", self.example.prompt), ("test", 16, True, 12))

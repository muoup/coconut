import json
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from data.arithmetic import ArithmeticStep, split
from data.dataset import LATENT
from data.difficulty import difficulty
from evaluate import held_out_examples
from test_coconut import CharacterTokenizer
from training.schedule import candidate_plans, continuous_batches, draw_batch


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            difficulty_start=1.0, difficulty_end=8.0, difficulty_epsilon=1.5, max_digits=3, placement="mixed",
            steps=24, batch_size=2, accumulation=2, max_depth=6, max_latents=8,
            explicit_fraction=0.15, replay_fraction=0.15, seed=42, curriculum="continuous",
        )

    def test_compression_is_global_even_on_replay(self):
        rng = Random(42)
        for progress, count in [(0, 4), (0.24, 4), (0.25, 2), (0.54, 2), (0.55, 1), (1, 1)]:
            plans = [next(candidate_plans(rng, progress, self.args)) for _ in range(100)]
            self.assertEqual({p.latents_per_step for p in plans}, {count})
            if progress == 0:
                self.assertTrue(all(p.hidden_steps == 0 for p in plans))
            else:
                self.assertEqual({p.source for p in plans}, {"explicit", "replay", "current"})
            for plan in plans:
                self.assertLessEqual(plan.hidden_steps, plan.depth)
                self.assertLessEqual(plan.hidden_steps * count, self.args.max_latents)

    def test_schedule_matches_batches_and_reproduces_holdout(self):
        args = self.args
        tokenizer = CharacterTokenizer()
        tokenizer.pad_token_id = 0
        held = split(args.seed, 0, 16, "medium")[1]
        with TemporaryDirectory() as directory:
            args.output = Path(directory)
            batches = list(continuous_batches(tokenizer, held, args))
            path = args.output / "schedule.jsonl"
            schedule = path.read_text()
            plans = [json.loads(line) for line in schedule.splitlines()]
            self.assertEqual(len(batches), args.steps * args.accumulation)
            for plan, batch in zip(plans, batches, strict=True):
                count = plan["hidden_steps"] * plan["latents_per_step"]
                self.assertTrue(batch["input_ids"].eq(LATENT).sum(dim=1).eq(count).all())
                self.assertEqual(len(plan["prompts"]), args.batch_size)
                self.assertTrue(all(abs(d - plan["target"]) <= args.difficulty_epsilon for d in plan["scores"]))
                self.assertEqual(len(plan["hidden"]), plan["hidden_steps"])
                self.assertTrue(batch["labels"][batch["input_ids"] == LATENT].eq(-100).all())
            list(continuous_batches(tokenizer, held, args))
            self.assertEqual(schedule, path.read_text())
            actual = held_out_examples(args.output, vars(args), args.seed, 16, "medium")
            self.assertEqual(actual, held)
            path.write_text(json.dumps({"prompts": [held[0].prompt]}) + "\n")
            actual = held_out_examples(args.output, vars(args), args.seed, 16, "medium")
            self.assertEqual(len(actual), 16)
            self.assertNotIn(held[0], actual)

    def test_score_adds_costs_before_logging_and_uses_digit_magnitudes(self):
        steps = (ArithmeticStep(12, "*", 9), ArithmeticStep(108, "-", 99), ArithmeticStep(9, "+", 1))
        self.assertEqual(ArithmeticStep(-99, "-", 1).max_digits, 3)
        self.assertAlmostEqual(2 ** difficulty(steps, (0, 2), 1), 192 + 2.5 + 32)
        self.assertAlmostEqual(2 ** difficulty(steps, (1,), 2), 6 + 40 + 1)
        self.assertAlmostEqual(2 ** difficulty(steps, (), 4), 6 + 2.5 + 1)

    def test_draws_respect_cap_score_and_placement(self):
        args = self.args
        schedule = Random(42)
        problems = Random(43)
        seen = set()
        kinds = set()
        for i in range(200):
            plans = candidate_plans(schedule, i / 199, args)
            plan, examples, scores = draw_batch(problems, plans, args, set(), seen)
            kinds.add(plan.placement)
            if plan.placement == "prefix":
                self.assertEqual(plan.hidden, tuple(range(plan.hidden_steps)))
            if plan.placement == "suffix":
                self.assertEqual(plan.hidden, tuple(range(plan.depth - plan.hidden_steps, plan.depth)))
            for example, score in zip(examples, scores, strict=True):
                self.assertTrue(all(step.max_digits <= args.max_digits for step in example.steps))
                self.assertEqual(score, difficulty(example.steps, plan.hidden, plan.latents_per_step))
                self.assertLessEqual(abs(score - plan.target), args.difficulty_epsilon)
        self.assertEqual(kinds, {"explicit", "prefix", "suffix", "random", "full"})

    def test_final_current_batch_is_fully_latent_and_prefix_ablation_is_contiguous(self):
        args = self.args
        args.placement = "prefix"
        args.explicit_fraction = args.replay_fraction = 0
        rng = Random(42)
        for i in range(101):
            plan = next(candidate_plans(rng, i / 100, args))
            self.assertEqual(plan.hidden, tuple(range(plan.hidden_steps)))
        self.assertEqual(plan.hidden_steps, plan.depth)
        self.assertEqual(plan.latents_per_step, 1)

    def test_impossible_band_fails_instead_of_silently_widening(self):
        self.args.difficulty_end = 100
        self.args.explicit_fraction = self.args.replay_fraction = 0
        with self.assertRaisesRegex(ValueError, "target 100"):
            next(candidate_plans(Random(42), 1.0, self.args))

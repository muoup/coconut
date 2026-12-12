import json
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from data.arithmetic import split
from data.dataset import LATENT
from evaluate import held_out_examples
from test_coconut import CharacterTokenizer
from training.schedule import continuous_batches, sample_plan


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            steps=24, batch_size=2, accumulation=2, max_depth=6, max_latents=8,
            explicit_fraction=0.15, replay_fraction=0.15, seed=42, curriculum="continuous",
        )

    def test_compression_is_global_even_on_replay(self):
        rng = Random(42)
        for progress, count in [(0, 4), (0.24, 4), (0.25, 2), (0.54, 2), (0.55, 1), (1, 1)]:
            plans = [sample_plan(rng, progress, self.args) for _ in range(100)]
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
            batches = continuous_batches(tokenizer, held, args)
            path = args.output / "schedule.jsonl"
            schedule = path.read_text()
            plans = [json.loads(line) for line in schedule.splitlines()]
            self.assertEqual(len(batches), args.steps * args.accumulation)
            for plan, batch in zip(plans, batches, strict=True):
                count = plan["hidden_steps"] * plan["latents_per_step"]
                self.assertTrue(batch["input_ids"].eq(LATENT).sum(dim=1).eq(count).all())
                self.assertEqual(len(plan["prompts"]), args.batch_size)
            continuous_batches(tokenizer, held, args)
            self.assertEqual(schedule, path.read_text())
            actual = held_out_examples(args.output, vars(args), args.seed, 16, "medium")
            self.assertEqual(actual, held)
            path.write_text(json.dumps({"prompts": [held[0].prompt]}) + "\n")
            actual = held_out_examples(args.output, vars(args), args.seed, 16, "medium")
            self.assertEqual(len(actual), 16)
            self.assertNotIn(held[0], actual)

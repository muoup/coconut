import json
from collections import Counter
from dataclasses import asdict, dataclass
from random import Random

from data.arithmetic import problem
from data.dataset import collate, encode


WEIGHTS = {"easy": (5, 4, 1), "medium": (1, 1, 1), "hard": (1, 1, 2)}


@dataclass(frozen=True)
class BatchPlan:
    depth: int
    difficulty: str
    hidden_steps: int
    latents_per_step: int
    source: str

    @property
    def mode(self):
        if not self.hidden_steps:
            return "explicit"
        return "full" if self.hidden_steps == self.depth else "partial"


def sample_plan(rng: Random, progress: float, args) -> BatchPlan:
    compression = 4 if progress < 0.25 else 2 if progress < 0.55 else 1
    draw = rng.random()
    level = progress
    if progress < 0.05 or draw < args.explicit_fraction:
        source = "explicit"
    elif draw < args.explicit_fraction + args.replay_fraction:
        source = "replay"
        level *= rng.random()
    else:
        source = "current"

    low = 1 + int(level * (args.max_depth - 1) / 2)
    high = min(args.max_depth, 2 + round(level * (args.max_depth - 1)))
    depth = rng.randint(low, high)
    difficulty = rng.choices(
        list(WEIGHTS), [(1 - level) ** 2, 2 * level * (1 - level) + 0.25, level ** 2]
    )[0]
    coverage = min(1.0, max(0.0, level + rng.uniform(-0.25, 0.35)))
    hidden = 0 if source == "explicit" else min(round(depth * coverage), args.max_latents // compression)
    return BatchPlan(depth, difficulty, hidden, compression, source)


def draw_problem(rng, plan, excluded, seen):
    for attempt in range(64):
        example = problem(rng, plan.depth, plan.difficulty, weights=WEIGHTS[plan.difficulty])
        if example.prompt in excluded:
            continue
        if example.prompt not in seen or attempt >= 32:
            seen.add(example.prompt)
            return example
    raise ValueError("Could not sample outside the evaluation set")


def continuous_batches(tokenizer, held_out, args):
    schedule = Random(args.seed)
    problems = Random(args.seed + 1)
    excluded = {example.prompt for example in held_out}
    seen = set()
    batches = []
    totals = Counter()
    with (args.output / "schedule.jsonl").open("w") as stream:
        for update in range(args.steps):
            progress = update / (args.steps - 1) if args.steps > 1 else 1.0
            for _ in range(args.accumulation):
                plan = sample_plan(schedule, progress, args)
                examples = [draw_problem(problems, plan, excluded, seen) for _ in range(args.batch_size)]
                rows = [encode(tokenizer, e, plan.hidden_steps, latents_per_step=plan.latents_per_step)
                        for e in examples]
                batches.append(collate(rows, tokenizer.pad_token_id))
                totals[plan.latents_per_step, plan.mode] += len(examples)
                record = dict(update=update + 1, **asdict(plan), prompts=[e.prompt for e in examples])
                print(json.dumps(record), file=stream)
    print(f"unique_problems={len(seen)} examples={sum(totals.values())}")
    for count in (4, 2, 1):
        print(f"latents_per_step={count} explicit={totals[count, 'explicit']} "
              f"partial={totals[count, 'partial']} full={totals[count, 'full']}")
    return batches

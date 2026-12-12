import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import ceil, exp, log2
from random import Random

from data.dataset import collate, encode
from data.difficulty import EXPLICIT, WEIGHTS, candidate, difficulty


@dataclass(frozen=True)
class BatchPlan:
    depth: int
    hidden: tuple[int, ...]
    latents_per_step: int
    source: str
    target: float
    placement: str

    @property
    def hidden_steps(self):
        return len(self.hidden)


def placement(rng, depth, count, policy):
    if not count:
        return "explicit", ()
    if count == depth:
        return "full", tuple(range(depth))
    kind = "prefix" if policy == "prefix" else rng.choices(["prefix", "suffix", "random"], [4, 2, 4])[0]
    if kind == "prefix":
        return kind, tuple(range(count))
    if kind == "suffix":
        return kind, tuple(range(depth - count, depth))
    return kind, tuple(sorted(rng.sample(range(depth), count)))


def configurations(args, target, compression, explicit, level):
    shapes = []
    weights = []
    for depth in range(1, args.max_depth + 1):
        limit = 0 if explicit else min(depth, args.max_latents // compression)
        minimum = 0 if explicit else ceil(depth * max(0, 2 * level - 1))
        for count in range(minimum, limit + 1):
            scale = count * 2 ** (4 - compression) + (depth - count) * 2 ** (4 - EXPLICIT)
            lower = log2(2 * scale)
            upper = log2(2 ** args.max_digits * max(WEIGHTS.values()) * scale)
            if lower > target + args.difficulty_epsilon or upper < target - args.difficulty_epsilon:
                continue
            desired = 1 + level * (args.max_depth - 1)
            distance = abs(depth - desired) / 2 + 4 * abs(count / depth - level)
            shapes.append((depth, count))
            weights.append(exp(-distance))
    return shapes, weights


def candidate_plans(rng: Random, progress: float, args):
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

    end = args.difficulty_end
    if source == "explicit":
        end = min(end, log2(args.max_depth) + args.max_digits + 4 - EXPLICIT)
    target = args.difficulty_start + level * (end - args.difficulty_start)
    shapes, weights = configurations(args, target, compression, source == "explicit", level)
    while shapes:
        index = rng.choices(range(len(shapes)), weights)[0]
        depth, count = shapes.pop(index)
        weights.pop(index)
        kind, hidden = placement(rng, depth, count, args.placement)
        yield BatchPlan(depth, hidden, compression, source, target, kind)
    raise ValueError(f"No feasible microbatch for {source} target {target:.3f} ± {args.difficulty_epsilon} "
                     f"with {compression} latents per step and {args.max_digits} digits")


def draw_batch(rng, plans, args, excluded, seen, *, size=None):
    size = args.batch_size if size is None else size
    for plan in plans:
        examples = []
        scores = []
        prompts = set()
        attempts = 2048 if plan.source == "gate" else 256 * size
        for attempt in range(attempts):
            example = candidate(rng, plan.depth, args.max_digits)
            if example is None or example.prompt in excluded or example.prompt in prompts:
                continue
            if example.prompt in seen and attempt < 128 * size:
                continue
            score = difficulty(example.steps, plan.hidden, plan.latents_per_step)
            if abs(score - plan.target) > args.difficulty_epsilon:
                continue
            examples.append(example)
            scores.append(score)
            prompts.add(example.prompt)
            if len(examples) == size:
                seen.update(prompts)
                return plan, examples, scores


def continuous_batches(tokenizer, held_out, args):
    schedule = Random(args.seed)
    problems = Random(args.seed + 1)
    excluded = {example.prompt for example in held_out}
    seen = set()
    totals = Counter()
    with (args.output / "schedule.jsonl").open("w") as stream:
        for update in range(args.steps):
            progress = update / (args.steps - 1) if args.steps > 1 else 1.0
            for _ in range(args.accumulation):
                plans = candidate_plans(Random(schedule.getrandbits(64)), progress, args)
                plan, examples, scores = draw_batch(problems, plans, args, excluded, seen)
                rows = [encode(tokenizer, e, plan.hidden, latents_per_step=plan.latents_per_step)
                        for e in examples]
                totals[plan.latents_per_step, plan.placement] += len(examples)
                record = dict(update=update + 1, **asdict(plan), hidden_steps=plan.hidden_steps,
                              scores=scores, prompts=[e.prompt for e in examples])
                print(json.dumps(record), file=stream)
                yield collate(rows, tokenizer.pad_token_id)
    print(f"unique_problems={len(seen)} examples={sum(totals.values())}")
    kinds = ("explicit", "prefix", "suffix", "random", "full")
    for count in (4, 2, 1):
        summary = " ".join(f"{kind}={totals[count, kind]}" for kind in kinds)
        print(f"latents_per_step={count} {summary}")

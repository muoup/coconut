import math
from dataclasses import dataclass, replace
from random import Random

import torch

from reasoning.layout import IGNORE, Layout
from tasks.task import Example


@dataclass(frozen=True)
class Prefix:
    low: float
    high: float
    preview_slots: int

    def __post_init__(self):
        if not 0 <= self.low <= self.high < 1 or self.preview_slots < 0:
            raise ValueError("Invalid prefix schedule")
        if (self.low == 0) != (self.high == 0) or bool(self.high) != bool(self.preview_slots):
            raise ValueError("Use zero slots for written warmup and positive slots for partial traces")


@dataclass(frozen=True)
class Continuation:
    example: Example
    slots: int
    hidden_tokens: int
    total_tokens: int


def continuations(examples, encoder, layout, prefix, *, seed=None):
    rng = Random(seed) if seed is not None else None
    plans = []
    for example in examples:
        steps = example.steps
        if not steps or any(not s.text.strip() for s in steps):
            raise ValueError("A written trace needs nonempty steps")
        trace = "".join(s.text for s in steps)
        total = len(encoder.tokens(trace))
        if not prefix.high:
            plans.append(Continuation(example, 0, 0, total))
            continue
        if len(steps) < 2:
            raise ValueError("Partial reasoning requires at least two steps")
        fraction = rng.uniform(prefix.low, prefix.high) if rng else (prefix.low + prefix.high) / 2
        sizes = [len(encoder.tokens("".join(s.text for s in steps[:i]))) for i in range(1, len(steps))]
        cut = min(range(len(sizes)), key=lambda i: abs(sizes[i] - fraction * total))
        hidden = sizes[cut]
        count = max(layout.min_slots, min(layout.max_slots, math.ceil(hidden / layout.compression)))
        suffix = replace(example, steps=steps[cut + 1:])
        plans.append(Continuation(suffix, count, hidden, total))
    return plans


def continuation_batch(encoder, plans):
    examples = [p.example for p in plans]
    batch = encoder.batch(examples, Layout(written_from=0), slots=[p.slots for p in plans])
    labels = batch["labels"]
    answer_lengths = torch.tensor([len(encoder.answer(e)) for e in examples])
    starts = batch["attention_mask"].sum(1) - answer_lengths
    batch["written_mask"] = labels.ne(IGNORE) & (torch.arange(labels.size(1)) < starts[:, None])
    batch["hidden_tokens"] = sum(p.hidden_tokens for p in plans)
    batch["trace_tokens"] = sum(p.total_tokens for p in plans)
    return batch

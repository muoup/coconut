from dataclasses import asdict, dataclass, field
from itertools import islice
from random import Random
from typing import Protocol


@dataclass(frozen=True)
class Step:
    text: str
    state: str | None = None


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str
    steps: tuple[Step, ...] = ()
    metadata: dict = field(default_factory=dict)

    @classmethod
    def load(cls, data):
        return cls(**{**data, "steps": tuple(Step(**s) for s in data["steps"])})

    @property
    def key(self):
        return self.metadata.get("key", self.prompt)


class Task(Protocol):
    def score(self, example: Example, answer: str) -> dict: ...


def splits(task, seed, *, encoder=None, limit=None, **sizes):
    if hasattr(task, "splits"):
        return task.splits(seed, encoder, limit, sizes)
    if hasattr(task, "pool"):
        train = held_out = task.pool(seed, encoder, limit)
    elif hasattr(task, "examples"):
        train = task.examples("train", seed, encoder, limit)
        held_out = task.examples("dev", seed, encoder, limit)
    else:
        rng = Random(seed)
        train = held_out = iter(lambda: task.sample(rng), None)
    seen = set()
    result = {}
    for name, size in sizes.items():
        rows = []
        source = train if name == "train" else held_out
        for example in islice(source, 100 * size):
            if example.key in seen:
                continue
            seen.add(example.key)
            rows.append(asdict(example))
            if len(rows) == size:
                break
        if len(rows) != size:
            raise ValueError(f"Could not sample {size} distinct {name} examples")
        result[name] = rows
    return result

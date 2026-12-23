from dataclasses import asdict, dataclass, field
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
    def sample(self, rng: Random) -> Example: ...
    def score(self, example: Example, answer: str) -> dict: ...


def splits(task, seed, **sizes):
    rng = Random(seed)
    seen = set()
    result = {}
    for name, size in sizes.items():
        rows = []
        for _ in range(100 * size):
            example = task.sample(rng)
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

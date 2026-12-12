import operator
from dataclasses import dataclass
from random import Random


OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
RANGES = {"easy": (1, 9), "medium": (10, 49), "hard": (50, 99)}
DEPTH = 4


@dataclass(frozen=True)
class ArithmeticStep:
    left: int
    symbol: str
    right: int

    @property
    def result(self):
        return OPERATIONS[self.symbol](self.left, self.right)

    @property
    def max_digits(self):
        return len(str(max(abs(self.left), abs(self.right), abs(self.result))))

    def __str__(self):
        return f"{self.left} {self.symbol} {self.right} = {self.result}"


@dataclass(frozen=True)
class Example:
    prompt: str
    steps: tuple[ArithmeticStep, ...]
    answer: str

    @classmethod
    def from_steps(cls, steps, *, coconut=True):
        expression = str(steps[0].left)
        for i, step in enumerate(steps):
            if i:
                expression = f"({expression})"
            expression = f"{expression} {step.symbol} {step.right}"
        if coconut:
            prompt = f"Evaluate {expression}. Give the final result as Answer: followed by the integer."
        else:
            prompt = f"Evaluate {expression}. Use one equation per step, then give just the integer."
        return cls(prompt, tuple(steps), str(steps[-1].result))


def problem(rng: Random, depth: int, difficulty: str | None = None) -> Example:
    bounds = RANGES[difficulty] if difficulty else (1, 9)
    value = rng.randint(*bounds) if difficulty else rng.randint(1, 99)
    steps = []
    for _ in range(depth):
        step = ArithmeticStep(value, rng.choice(tuple(OPERATIONS)), rng.randint(*bounds))
        steps.append(step)
        value = step.result
    return Example.from_steps(steps, coconut=bool(difficulty))


def split(seed: int, train_size: int, eval_size: int, difficulty: str | None = None):
    rng = Random(seed)
    seen = set()
    examples = []
    while len(examples) < train_size + eval_size:
        depth = DEPTH if difficulty else rng.randint(1, DEPTH)
        example = problem(rng, depth, difficulty)
        if example.prompt not in seen:
            seen.add(example.prompt)
            examples.append(example)
    return examples[eval_size:], examples[:eval_size]

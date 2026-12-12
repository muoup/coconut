import operator
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Example:
    prompt: str
    steps: tuple[str, ...]
    answer: str


OPERATIONS = (("+", operator.add), ("-", operator.sub), ("*", operator.mul))
RANGES = {"easy": (1, 9), "medium": (10, 49), "hard": (50, 99)}
DEPTH = 4


def problem(rng: Random, depth: int, difficulty: str | None = None, *, weights=None) -> Example:
    bounds = RANGES[difficulty] if difficulty else (1, 9)
    value = rng.randint(*bounds) if difficulty else rng.randint(1, 99)
    expression = str(value)
    steps = []
    for i in range(depth):
        symbol, operation = rng.choice(OPERATIONS) if weights is None else rng.choices(OPERATIONS, weights)[0]
        operand = rng.randint(*bounds)
        if i:
            expression = f"({expression})"
        expression = f"{expression} {symbol} {operand}"
        result = operation(value, operand)
        steps.append(f"{value} {symbol} {operand} = {result}")
        value = result

    if difficulty:
        prompt = f"Evaluate {expression}. Give the final result as Answer: followed by the integer."
    else:
        prompt = f"Evaluate {expression}. Use one equation per step, then give just the integer."
    return Example(prompt, tuple(steps), str(value))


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

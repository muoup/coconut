from math import log2
from random import Random

from data.arithmetic import ArithmeticStep, Example, OPERATIONS


WEIGHTS = {"+": 1.0, "-": 1.25, "*": 3.0}
EXPLICIT = 6


def difficulty(steps, hidden, latents_per_step):
    cost = 0.0
    for i, step in enumerate(steps):
        length = latents_per_step if i in hidden else EXPLICIT
        cost += WEIGHTS[step.symbol] * 2 ** (step.max_digits + 4 - length)
    return log2(cost)


def operand(rng: Random, max_digits: int):
    digits = rng.randint(1, max_digits)
    return rng.randrange(10 ** (digits - 1), 10 ** digits)


def candidate(rng: Random, depth: int, max_digits: int) -> Example | None:
    value = operand(rng, max_digits)
    steps = []
    for _ in range(depth):
        step = ArithmeticStep(value, rng.choice(tuple(OPERATIONS)), operand(rng, max_digits))
        if step.max_digits > max_digits or (step.symbol == "*" and (abs(value) <= 1 or step.right == 1)):
            return None
        steps.append(step)
        value = step.result
    return Example.from_steps(steps)

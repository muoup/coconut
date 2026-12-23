import operator
import re
from dataclasses import dataclass
from random import Random

from tasks.task import Example, Step


OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@dataclass(frozen=True)
class Arithmetic:
    depth: int = 4
    low: int = 10
    high: int = 49
    operations: str = "+-*"

    def sample(self, rng: Random):
        value = rng.randint(self.low, self.high)
        expression = str(value)
        steps = []
        for i in range(self.depth):
            symbol = rng.choice(self.operations)
            operand = rng.randint(self.low, self.high)
            result = OPERATIONS[symbol](value, operand)
            steps.append(Step(f"{value} {symbol} {operand} = {result}\n", str(result)))
            if i:
                expression = f"({expression})"
            expression += f" {symbol} {operand}"
            value = result
        prompt = f"Evaluate {expression}. Answer with just the integer."
        return Example(prompt, str(value), tuple(steps))

    def score(self, example, answer):
        valid = re.fullmatch(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", answer)
        return dict(correct=answer == example.answer, invalid=not valid,
                    numeric_match=bool(valid) and int(answer.replace(",", "")) == int(example.answer))

    def recover(self, example, hidden, trace):
        return trace.split()[:1] == [example.steps[hidden - 1].state]

from dataclasses import dataclass
from random import Random
from string import ascii_uppercase

from tasks.task import Example, Step


@dataclass(frozen=True)
class Traversal:
    depth: int = 4
    nodes: int = 8

    def __post_init__(self):
        if not 1 <= self.depth < self.nodes <= 26:
            raise ValueError("Use 1 <= depth < nodes <= 26")

    def sample(self, rng: Random):
        cycle = list(ascii_uppercase[:self.nodes])
        rng.shuffle(cycle)
        links = dict(zip(cycle, cycle[1:] + cycle[:1]))
        rows = [f"{a} -> {b}" for a, b in links.items()]
        rng.shuffle(rows)
        prompt = "\n".join(rows) + f"\nStart at {cycle[0]}. Follow {self.depth} links. Answer with one letter."
        steps = tuple(Step(" " + node, node) for node in cycle[1:self.depth])
        key = "".join(links[a] for a in sorted(links))
        return Example(prompt, cycle[self.depth], steps, {"links": links, "key": key})

    def score(self, example, answer):
        return dict(correct=answer == example.answer, invalid=answer not in set(example.metadata["links"]))

    def recover(self, example, hidden, trace):
        return trace.split()[:1] == [example.steps[hidden].state]

    def counterfactual(self, recipient, donor, index):
        state = donor.steps[index].state
        for _ in range(index + 1, self.depth):
            state = recipient.metadata["links"][state]
        return state

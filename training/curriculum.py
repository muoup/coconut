from dataclasses import dataclass
from random import Random


@dataclass
class Progress:
    stage: int = 0
    step: int = 0
    update: int = 0
    best: float = -1
    stale: int = 0
    status: str = "running"
    elapsed: float = 0.0
    pending_validation: bool = False

    def observe(self, stage, metrics, patience, last):
        value = metrics[stage.metric]
        improved = value > self.best
        if improved:
            self.best = value
            self.stale = 0
        else:
            self.stale += 1
        passed = stage.threshold is not None and value >= stage.threshold
        if passed or self.step == stage.updates or self.stale >= patience:
            if stage.threshold is not None and not passed:
                self.status = "stopped"
            elif last:
                self.status = "complete"
            else:
                self.stage += 1
                self.step = self.stale = 0
                self.best = -1
        return improved


class Sampler:
    def __init__(self, examples, seed):
        self.examples = examples
        self.rng = Random(seed)
        self.order = []

    def draw(self, count):
        batch = []
        while len(batch) < count:
            if not self.order:
                self.order = list(range(len(self.examples)))
                self.rng.shuffle(self.order)
            batch.append(self.examples[self.order.pop()])
        return batch

    def state_dict(self):
        return dict(order=self.order, rng=self.rng.getstate())

    def restore(self, state):
        self.order = state["order"]
        self.rng.setstate(state["rng"])

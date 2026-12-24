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
    def __init__(self, examples, seed, bucket=None):
        self.examples = examples
        self.rng = Random(seed)
        self.bucket = bucket
        self.order = []
        self.buckets = {}

    def _refill(self):
        if self.bucket is None:
            self.order = list(range(len(self.examples)))
            self.rng.shuffle(self.order)
            return
        groups = {}
        for index, example in enumerate(self.examples):
            groups.setdefault(self.bucket(example), []).append(index)
        for indices in groups.values():
            self.rng.shuffle(indices)
        self.buckets = groups

    def draw(self, count):
        if self.bucket is None:
            batch = []
            while len(batch) < count:
                if not self.order:
                    self._refill()
                batch.append(self.examples[self.order.pop()])
            return batch
        if not self.buckets:
            self._refill()
        keys = sorted(self.buckets)
        weights = [len(self.buckets[k]) for k in keys]
        key = self.rng.choices(keys, weights=weights, k=1)[0]
        group = self.buckets[key]
        chosen = [group.pop() for _ in range(min(count, len(group)))]
        if not group:
            del self.buckets[key]
        return [self.examples[i] for i in chosen]

    def state_dict(self):
        return dict(order=self.order, buckets=self.buckets, rng=self.rng.getstate())

    def restore(self, state):
        self.order = state["order"]
        self.buckets = state.get("buckets", {})
        self.rng.setstate(state["rng"])

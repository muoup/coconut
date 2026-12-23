from dataclasses import dataclass
from random import Random

from tasks.task import Task, splits


@dataclass(frozen=True)
class Mixture:
    sources: dict[str, tuple[Task, int]]

    def splits(self, seed, encoder, limit, sizes):
        total = sum(weight for _, weight in self.sources.values())
        if any(size % total for size in sizes.values()):
            raise ValueError("Split sizes must be multiples of the total mixture weight")
        result = {name: [] for name in sizes}
        for source, (task, weight) in self.sources.items():
            counts = {name: size // total * weight for name, size in sizes.items()}
            data = splits(task, seed, encoder=encoder, limit=limit, **counts)
            for name, rows in data.items():
                for row in rows:
                    metadata = row["metadata"]
                    metadata["source"] = source
                    metadata["key"] = source + "/" + metadata["key"]
                result[name].extend(rows)
        for rows in result.values():
            Random(seed).shuffle(rows)
        return result

    def score(self, example, answer):
        source = example.metadata["source"]
        task, _ = self.sources[source]
        return dict(source=source, **task.score(example, answer))

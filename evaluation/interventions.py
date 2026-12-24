from dataclasses import replace

from reasoning.layout import Layout


def shuffle(examples, states):
    groups = {}
    for i, example in enumerate(examples):
        length = len(states[i]) if isinstance(states, list) else None
        groups.setdefault((example.metadata.get("source"), length), []).append(i)
    order = list(range(len(examples)))
    for indices in groups.values():
        for i, index in enumerate(indices):
            order[index] = indices[i - 1]
    if isinstance(states, list):
        targets = {i: dict(donor=donor if donor != i else None, shuffle_coverage=donor != i)
                   for i, donor in enumerate(order)}
        return [states[donor] for donor in order], targets
    return {i: s[order] for i, s in enumerate(states.unbind(1))}, {}


def interventions(task, examples, layout, states):
    deleted = Layout() if layout.adaptive else replace(layout, slots=0)
    yield "deleted", deleted, {}, {}
    if isinstance(states, list):
        yield "zeroed", layout, [s.new_zeros(s.shape) for s in states], {}
        yield "shuffled", layout, *shuffle(examples, states)
        return
    yield "zeroed", layout, {i: s.new_zeros(s.shape) for i, s in enumerate(states.unbind(1))}, {}
    yield "shuffled", layout, *shuffle(examples, states)
    yield "mean", layout, {i: s.mean(0).expand_as(s) for i, s in enumerate(states.unbind(1))}, {}
    for slot, values in enumerate(states.unbind(1)):
        donors = []
        targets = {}
        for row, recipient in enumerate(examples):
            donor = (row + 1) % len(examples)
            if hasattr(task, "counterfactual") and slot < len(recipient.steps):
                for offset in range(1, len(examples)):
                    candidate = (row + offset) % len(examples)
                    other = examples[candidate]
                    if slot >= len(other.steps):
                        continue
                    expected = task.counterfactual(recipient, other, slot)
                    if len({expected, recipient.answer, other.answer}) == 3:
                        donor = candidate
                        targets[row] = dict(counterfactual=expected, donor_answer=other.answer, donor=donor)
                        break
            donors.append(donor)
        yield f"swap-{slot + 1}", layout, {slot: values[donors]}, targets

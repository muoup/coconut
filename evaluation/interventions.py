from dataclasses import replace


def interventions(task, examples, layout, states):
    yield "deleted", replace(layout, slots=0), {}, {}
    yield "zeroed", layout, {i: s.new_zeros(s.shape) for i, s in enumerate(states.unbind(1))}, {}
    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault(example.metadata.get("source"), []).append(index)
    order = list(range(len(examples)))
    for indices in groups.values():
        for i, index in enumerate(indices):
            order[index] = indices[i - 1]
    yield "shuffled", layout, {i: s[order] for i, s in enumerate(states.unbind(1))}, {}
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

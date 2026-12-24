from statistics import mean

import torch
from torch.nn import functional as F

from evaluation.interventions import interventions, shuffle
from model.inference import generate
from reasoning.coconut import diagnostics
from reasoning.layout import LATENT, Layout


def answer_nll(model, encoder, examples, layout, states):
    slots = [len(s) for s in states] if isinstance(states, list) else None
    batch = encoder.batch(examples, layout, slots=slots)
    ids = batch["input_ids"].to(model.device)
    mask = batch["attention_mask"].to(model.device)
    hidden = replay(model, ids, mask, states)
    lengths = torch.tensor([len(encoder.answer(e)) for e in examples], device=model.device)
    starts = mask.sum(1) - lengths
    after_start = torch.arange(ids.size(1), device=model.device) >= starts[:, None]
    rows, cols = (after_start & mask.bool()).nonzero(as_tuple=True)
    logits = model.project(hidden[rows, cols - 1])
    losses = F.cross_entropy(logits.float(), ids[rows, cols], reduction="none")
    return losses.new_zeros(len(ids)).index_add_(0, rows, losses).tolist()


def replay(model, ids, mask, states):
    embeddings = model.embed(ids.clamp_min(0))
    if isinstance(states, list):
        nonempty = [s for s in states if len(s)]
        if nonempty:
            embeddings[ids == LATENT] = torch.cat(nonempty, dim=0).to(embeddings.dtype)
    elif states is not None:
        embeddings[ids == LATENT] = states.flatten(0, 1)
    return model.backbone(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state


def score(task, encoder, example, layout, tokens):
    complete = tokens[-1] == encoder.eos
    content = tokens[:-1] if complete else tokens
    text = encoder.tokenizer.decode(content, skip_special_tokens=False)
    written = layout.written_from is not None
    trace, answer, count = "", text, 0
    boundary = encoder.boundary[0] in content
    if written:
        count = content.index(encoder.boundary[0]) if boundary else len(content)
        trace = encoder.tokenizer.decode(content[:count], skip_special_tokens=False)
        answer = encoder.tokenizer.decode(content[count + 1:], skip_special_tokens=False)
    answer = answer.strip()
    scores = task.score(example, answer)
    scores["invalid"] |= written and not boundary
    scores["correct"] &= complete and not scores["invalid"]
    if "numeric_match" in scores:
        scores["numeric_match"] &= complete and not scores["invalid"]
    if written:
        scores["trace_match"] = boundary and trace.split() == layout.trace(example).split()
        if layout.written_from and hasattr(task, "recover"):
            scores["recovery"] = task.recover(example, layout.written_from, trace)
    return dict(output=text, predicted=answer, generated_tokens=len(tokens), reasoning_tokens=count,
                truncated=not complete, **scores)


def summarize(rows, layout):
    slots = mean(r["latent_slots"] for r in rows) if "latent_slots" in rows[0] else layout.slots
    metrics = dict(examples=len(rows), latent_positions=slots if layout.adaptive else layout.latents,
                   pause_positions=layout.slots if layout.pause else 0)
    for key in rows[0]:
        if isinstance(rows[0][key], (bool, float, int)) and key not in ("row", "donor"):
            metrics["accuracy" if key == "correct" else key] = mean(r[key] for r in rows)
    sources = sorted({row["source"] for row in rows if "source" in row})
    for source in sources:
        subset = [row for row in rows if row["source"] == source]
        metrics[f"{source}_accuracy"] = mean(row["correct"] for row in subset)
        for key in ("answer_nll", "teacher_nll", "latent_slots", "target_slots", "slot_mae", "at_cap",
                    "target_clipped", "shuffle_coverage"):
            if key in subset[0]:
                metrics[f"{source}_{key}"] = mean(row[key] for row in subset)
    swaps = [r for r in rows if "counterfactual" in r]
    if swaps:
        metrics["eligible"] = len(swaps)
        for key in ("counterfactual", "donor_answer"):
            metrics[key + "_match"] = mean(not r["truncated"] and not r["invalid"] and
                                           r["predicted"] == r[key] for r in swaps)
    metrics["reasoning_positions"] = metrics["reasoning_tokens"] + slots
    return metrics


def shuffle_effect(metrics, baseline, changed):
    pairs = [(a, b) for a, b in zip(baseline, changed, strict=True) if b.get("shuffle_coverage")]
    if pairs:
        metrics["shuffle_nll_increase"] = mean(b["answer_nll"] - a["answer_nll"] for a, b in pairs)
        metrics["shuffle_accuracy_drop"] = mean(a["correct"] - b["correct"] for a, b in pairs)


@torch.inference_mode()
def evaluate(model, encoder, task, examples, layout, limit, batch_size, *, controls=False, prefixes=False,
             teacher=False):
    model.adapter.eval()

    annotated = layout.adaptive and all(e.steps for e in examples)
    required = [layout.required_slots(e, encoder) for e in examples] if annotated else []
    budgets = [min(layout.max_slots, n) for n in required]

    def run(plan, replacements, targets, *, compare_teacher=False, oracle=False):
        predictions, history = [], []
        for start in range(0, len(examples), batch_size):
            group = slice(start, start + batch_size)
            batch = examples[group]
            change = (replacements[group] if isinstance(replacements, list)
                      else {i: s[group] for i, s in replacements.items()})
            result = generate(model, encoder, [e.prompt for e in batch], plan, limit,
                              replacements=change or None, forced_slots=budgets[group] if oracle else None)
            if result.states is not None:
                history.append(result.states)
            losses = answer_nll(model, encoder, batch, plan, result.states)
            for idx, (example, output, loss) in enumerate(zip(batch, result.tokens, losses, strict=True)):
                row = start + idx
                entry = score(task, encoder, example, plan, output)
                if isinstance(result.states, list):
                    used = len(result.states[idx])
                    entry.update(latent_slots=used, at_cap=used == plan.max_slots)
                    if budgets:
                        entry.update(target_slots=budgets[row], slot_mae=abs(used - budgets[row]),
                                     target_clipped=required[row] > plan.max_slots)
                predictions.append(dict(row=row, expected=example.answer, answer_nll=loss,
                                        **entry, **targets.get(row, {})))
            if compare_teacher:
                if compare_teacher == "frozen":
                    with model.adapter.disable_adapter():
                        hinted = answer_nll(model, encoder, batch, Layout(written_from=0), None)
                else:
                    hinted = answer_nll(model, encoder, batch, Layout(written_from=0), None)
                for prediction, loss in zip(predictions[group], hinted, strict=True):
                    prediction["teacher_nll"] = loss
        metrics = summarize(predictions, plan)
        if history and isinstance(history[0], list):
            states = [s for chunk in history for s in chunk]
        else:
            states = torch.cat(history) if history else None
        if states is not None:
            metrics.update(diagnostics(states))
        return metrics, predictions, states

    metrics, normal, states = run(layout, {}, {}, compare_teacher=teacher)
    yield "normal", metrics, normal
    if controls and states is not None:
        for name, plan, change, targets in interventions(task, examples, layout, states):
            if controls is not True and name not in controls:
                continue
            metrics, predictions, _ = run(plan, change, targets)
            if name == "shuffled" and layout.adaptive:
                shuffle_effect(metrics, normal, predictions)
            yield name, metrics, predictions
        if annotated and (controls is True or "oracle" in controls or "oracle_shuffled" in controls):
            metrics, oracle, states = run(layout, {}, {}, oracle=True)
            if controls is True or "oracle" in controls:
                yield "oracle", metrics, oracle
            if controls is True or "oracle_shuffled" in controls:
                metrics, predictions, _ = run(layout, *shuffle(examples, states))
                shuffle_effect(metrics, oracle, predictions)
                yield "oracle_shuffled", metrics, predictions
    if prefixes and layout.slots:
        for k in range(1, min(layout.slots, min(len(e.steps) for e in examples) - 1) + 1):
            if k == layout.written_from:
                continue
            metrics, predictions, _ = run(Layout(k, k, layout.pause), {}, {})
            yield f"prefix-{k}", metrics, predictions

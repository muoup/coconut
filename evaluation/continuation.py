from statistics import mean

import torch
from torch.nn import functional as F

from evaluation.evaluate import replay
from evaluation.interventions import shuffle
from model.inference import Decoder
from reasoning.continuation import continuation_batch, continuations
from reasoning.layout import IGNORE


def prefix_states(model, encoder, plans):
    prompts = [torch.tensor(encoder.prompt(p.example.prompt), device=model.device) for p in plans]
    decoder = Decoder(model, prompts, cached=True)
    states = []
    for _ in range(max(p.slots for p in plans)):
        if states:
            decoder.advance(states[-1][:, None])
        states.append(model.feedback(decoder.hidden))
    history = torch.stack(states, dim=1)
    return [row[:plan.slots] for row, plan in zip(history, plans, strict=True)]


def score_continuations(model, encoder, plans, states):
    batch = continuation_batch(encoder, plans)
    hidden = replay(model, batch["input_ids"].to(model.device), batch["attention_mask"].to(model.device), states)
    labels = batch["labels"]
    rows, columns = labels.ne(IGNORE).nonzero(as_tuple=True)
    logits = model.project(hidden[rows.to(model.device), columns.to(model.device) - 1])
    expected = labels[rows, columns].to(model.device)
    losses = F.cross_entropy(logits.float(), expected, reduction="none").cpu()
    correct = logits.argmax(dim=-1).eq(expected).cpu()
    written = batch["written_mask"].sum(1).tolist()
    results = []
    for i, plan in enumerate(plans):
        first = len(encoder.tokens(plan.example.steps[0].text))
        mask = rows == i
        loss = losses[mask]
        results.append(dict(latent_slots=plan.slots, hidden_tokens=plan.hidden_tokens,
                            trace_tokens=plan.total_tokens, written_ce=loss[:written[i]].mean().item(),
                            conditional_answer_nll=loss[written[i]:].sum().item(),
                            first_step_ce=loss[:first].mean().item(), recovery=correct[mask][:first].all().item()))
    return results


@torch.inference_mode()
def evaluate_continuations(model, encoder, examples, stage, batch_size, *, controls=False):
    model.adapter.eval()
    plans = continuations(examples, encoder, stage.layout, stage.prefix)
    groups = [slice(i, i + batch_size) for i in range(0, len(plans), batch_size)]
    states = None
    if stage.prefix.high:
        states = [s for group in groups for s in prefix_states(model, encoder, plans[group])]

    def run(history, targets):
        rows = []
        for group in groups:
            change = history[group] if history is not None else None
            rows.extend(score_continuations(model, encoder, plans[group], change))
        for i, row in enumerate(rows):
            row.update(row=i, source=examples[i].metadata.get("source"), **targets.get(i, {}))
        metrics = {key: mean(row[key] for row in rows)
                   for key in ("written_ce", "conditional_answer_nll", "first_step_ce", "recovery")}
        metrics.update(examples=len(rows), mean_latent_slots=mean(p.slots for p in plans),
                       hidden_fraction=sum(p.hidden_tokens for p in plans) / sum(p.total_tokens for p in plans))
        for source in {r["source"] for r in rows if r["source"]}:
            subset = [r for r in rows if r["source"] == source]
            for key in ("first_step_ce", "recovery"):
                metrics[f"{source}_{key}"] = mean(r[key] for r in subset)
        return metrics, rows

    metrics, intact = run(states, {})
    yield "continuation", metrics, intact
    if controls and states is not None:
        metrics, changed = run(*shuffle(examples, states))
        pairs = [(a, b) for a, b in zip(intact, changed, strict=True) if b["shuffle_coverage"]]
        metrics["shuffle_coverage"] = len(pairs) / len(plans)
        if pairs:
            metrics["shuffle_first_step_increase"] = mean(b["first_step_ce"] - a["first_step_ce"] for a, b in pairs)
        yield "continuation_shuffled", metrics, changed

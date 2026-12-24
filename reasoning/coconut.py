from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import functional as F

from model.cache import cached_forward
from reasoning.layout import LATENT, IGNORE


@dataclass
class StepLoss:
    ce: torch.Tensor
    thoughts: list[torch.Tensor]
    alignment: torch.Tensor | None = None
    kl: torch.Tensor | None = None
    stop: torch.Tensor | None = None
    unclipped_norms: list[torch.Tensor] | None = None
    written_ce: torch.Tensor | None = None


def full_forward(backbone, embeddings, positions, attention_mask, feedback):
    rows = torch.arange(len(embeddings), device=embeddings.device)
    thoughts = []
    for ends in positions.T:
        width = ends.max().item()
        ends = ends.to(embeddings.device)
        mask = torch.arange(width, device=embeddings.device) < ends[:, None]
        output = backbone(inputs_embeds=embeddings[:, :width], attention_mask=mask.long(), use_cache=False)
        thought = feedback(output.last_hidden_state[rows, ends - 1])
        thoughts.append(thought)
        embeddings = embeddings.index_put((rows, ends), thought)
    output = backbone(inputs_embeds=embeddings, attention_mask=attention_mask, use_cache=False)
    return output.last_hidden_state, thoughts


@torch.no_grad()
def teacher_state(model, batch):
    ids = batch["teacher_ids"].to(model.device)
    lengths = batch["teacher_lengths"].to(model.device)
    mask = torch.arange(ids.size(1), device=model.device) < lengths[:, None]
    output = model.backbone(input_ids=ids, attention_mask=mask.long(), use_cache=False)
    return output.last_hidden_state[torch.arange(len(ids), device=model.device), lengths - 1].float()


def teacher_logits(model, batch, *, trainable=False):
    ids = batch["teacher_ids"].to(model.device)
    mask = batch["teacher_mask"].to(model.device)
    labels = batch["teacher_labels"][:, 1:]
    rows, columns = labels.ne(IGNORE).nonzero(as_tuple=True)
    adapter = nullcontext() if trainable else model.adapter.disable_adapter()
    with adapter, torch.set_grad_enabled(trainable and torch.is_grad_enabled()):
        hidden = model.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return model.project(hidden[rows.to(model.device), columns.to(model.device)]).float()


def halting_loss(model, hidden, positions):
    rows = torch.arange(len(positions), device=model.device)
    slot_hidden = hidden[rows[:, None], positions.to(model.device)]
    logits = model.feedback.stop_logit(slot_hidden)
    halt = F.binary_cross_entropy_with_logits(logits[:, -1], torch.ones_like(logits[:, -1]), reduction="none")
    if logits.size(1) == 1:
        return halt
    cont = F.binary_cross_entropy_with_logits(logits[:, :-1], torch.zeros_like(logits[:, :-1]),
                                              reduction="none").mean(dim=1)
    return 0.5 * cont + 0.5 * halt


def training_loss(model, batch, targets, *, cached=True, diagnose=False, temperature=2.0,
                  teacher_scores=None, written_targets=0):
    teacher = teacher_state(model, batch) if "teacher_lengths" in batch else None
    if temperature is not None and teacher_scores is None and "teacher_labels" in batch:
        teacher_scores = teacher_logits(model, batch)
    ids = batch["input_ids"]
    slots = ids.eq(LATENT)
    counts = slots.sum(dim=1)
    if not counts.eq(counts[0]).all():
        raise ValueError("Use equal latent counts within a microbatch")
    positions = slots.nonzero(as_tuple=True)[1].view(len(ids), -1)
    embeddings = model.embed(ids.clamp_min(0).to(model.device))
    mask = batch["attention_mask"].to(model.device)
    forward = cached_forward if cached and positions.size(1) else full_forward
    norms = [] if diagnose and model.feedback.latent_grad_clip else None
    feedback = partial(model.feedback, unclipped_norms=norms) if norms is not None else model.feedback
    hidden, thoughts = forward(model.backbone, embeddings, positions, mask, feedback)
    if diagnose:
        for thought in thoughts:
            thought.retain_grad()

    labels = batch["labels"][:, 1:]
    rows, columns = labels.ne(IGNORE).nonzero(as_tuple=True)
    expected = labels[rows, columns].to(model.device)
    logits = model.project(hidden[rows.to(model.device), columns.to(model.device)])
    written_ce = None
    if "written_mask" in batch:
        if not written_targets:
            raise ValueError("Supply the written target count for continuation loss")
        written = batch["written_mask"][:, 1:][rows, columns].to(model.device)
        losses = F.cross_entropy(logits.float(), expected, reduction="none")
        written_ce = (losses * written).sum() / written_targets
        loss = (losses * ~written).sum() / targets
    else:
        loss = F.cross_entropy(logits.float(), expected, reduction="sum") / targets
    alignment = None
    if teacher is not None:
        boundary = labels.ne(IGNORE).long().argmax(dim=1).to(model.device)
        student = hidden[torch.arange(len(ids), device=model.device), boundary].float()
        alignment = 1 - F.cosine_similarity(student, teacher, dim=-1)
    kl = None
    if temperature is not None and teacher_scores is not None:
        t_log_probs = F.log_softmax(teacher_scores.detach() / temperature, dim=-1)
        s_log_probs = F.log_softmax(logits.float() / temperature, dim=-1)
        kl = F.kl_div(s_log_probs, t_log_probs, log_target=True, reduction="sum") * (temperature ** 2) / targets
    stop = None
    if written_ce is None and model.feedback.stopper is not None and positions.size(1):
        stop = halting_loss(model, hidden, positions)
    return StepLoss(loss, thoughts, alignment, kl, stop, norms, written_ce)


@torch.no_grad()
def diagnostics(states):
    if isinstance(states, torch.Tensor):
        values = states.float()
        result = {"latent_norm": values.norm(dim=-1).mean(0).tolist()}
        if values.size(1) > 1:
            result["adjacent_cosine"] = torch.cosine_similarity(values[:, 1:], values[:, :-1], dim=-1).mean(0).tolist()
        if values.size(0) > 1:
            cross = torch.cosine_similarity(values, values.roll(1, 0), dim=-1).mean(0).tolist()
            result["cross_example_cosine"] = cross
            result["cross_example_cosine_mean"] = sum(cross) / len(cross)
        return result
    counts = [len(s) for s in states]
    result = {
        "mean_latent_slots": sum(counts) / len(counts),
        "min_latent_slots": min(counts),
        "max_latent_slots": max(counts),
    }
    max_k = max(counts, default=0)
    norms, adjacent, cross = [], [], []
    for t in range(max_k):
        active = torch.stack([s[t].float() for s in states if len(s) > t])
        norms.append(active.norm(dim=-1).mean().item())
        if len(active) > 1:
            cross.append(torch.cosine_similarity(active, active.roll(1, 0), dim=-1).mean().item())
        if t + 1 < max_k:
            pairs = [(s[t + 1].float(), s[t].float()) for s in states if len(s) > t + 1]
            if pairs:
                curr, prev = map(torch.stack, zip(*pairs))
                adjacent.append(torch.cosine_similarity(curr, prev, dim=-1).mean().item())
    if norms:
        result["latent_norm"] = norms
    if adjacent:
        result["adjacent_cosine"] = adjacent
    if cross:
        result["cross_example_cosine"] = cross
        result["cross_example_cosine_mean"] = sum(cross) / len(cross)
    return result

import torch
from torch.nn import functional as F

from model.cache import cached_forward
from reasoning.layout import LATENT, IGNORE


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


def training_loss(model, batch, targets, *, cached=True, diagnose=False):
    teacher = teacher_state(model, batch) if "teacher_ids" in batch else None
    ids = batch["input_ids"]
    slots = ids.eq(LATENT)
    counts = slots.sum(dim=1)
    if not counts.eq(counts[0]).all():
        raise ValueError("Use equal latent counts within a microbatch")
    positions = slots.nonzero(as_tuple=True)[1].view(len(ids), -1)
    embeddings = model.embed(ids.clamp_min(0).to(model.device))
    mask = batch["attention_mask"].to(model.device)
    forward = cached_forward if cached and positions.size(1) else full_forward
    hidden, thoughts = forward(model.backbone, embeddings, positions, mask, model.feedback)
    if diagnose:
        for thought in thoughts:
            thought.retain_grad()

    labels = batch["labels"][:, 1:]
    rows, columns = labels.ne(IGNORE).nonzero(as_tuple=True)
    expected = labels[rows, columns].to(model.device)
    logits = model.project(hidden[rows.to(model.device), columns.to(model.device)])
    loss = F.cross_entropy(logits.float(), expected, reduction="sum") / targets
    alignment = None
    if teacher is not None:
        boundary = labels.ne(IGNORE).long().argmax(dim=1).to(model.device)
        student = hidden[torch.arange(len(ids), device=model.device), boundary].float()
        alignment = 1 - F.cosine_similarity(student, teacher, dim=-1)
    return loss, thoughts, alignment


@torch.no_grad()
def diagnostics(states):
    values = states.float()
    result = {"latent_norm": values.norm(dim=-1).mean(0).tolist()}
    if values.size(1) > 1:
        result["adjacent_cosine"] = torch.cosine_similarity(values[:, 1:], values[:, :-1], dim=-1).mean(0).tolist()
    if values.size(0) > 1:
        result["cross_example_cosine"] = torch.cosine_similarity(values, values.roll(1, 0), dim=-1).mean(0).tolist()
    return result

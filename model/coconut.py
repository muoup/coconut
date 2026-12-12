import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data.dataset import LATENT


def rollout(model, prompts: list[torch.Tensor], depth: int) -> list[torch.Tensor]:
    backbone = model.get_base_model().model
    embed = model.get_input_embeddings()
    inputs = embed(pad_sequence(prompts, batch_first=True))
    lengths = torch.tensor([len(p) for p in prompts], device=model.device)
    rows = torch.arange(len(prompts), device=model.device)
    thoughts = []
    for step in range(depth):
        mask = torch.arange(inputs.size(1), device=model.device) < lengths[:, None]
        output = backbone(inputs_embeds=inputs, attention_mask=mask.long(), use_cache=False)
        thought = output.last_hidden_state[rows, lengths - 1]
        thoughts.append(thought)
        if step + 1 < depth:
            inputs = F.pad(inputs, (0, 0, 0, 1))
            inputs[rows, lengths] = thought
            lengths = lengths + 1
    return thoughts


def training_loss(model, batch, targets: int, latent_count: int, diagnose: bool = False, *,
                  per_example: bool = False):
    device = model.device
    ids = batch["input_ids"].to(device, non_blocking=True)
    inputs = {"attention_mask": batch["attention_mask"].to(device, non_blocking=True)}
    thoughts = []
    if latent_count:
        slots = batch["input_ids"] == LATENT
        if not torch.all(slots.sum(dim=1) == latent_count):
            raise ValueError("All examples in a microbatch must share a latent count")
        starts = slots.int().argmax(dim=1).tolist()
        prompts = [row[:start] for row, start in zip(ids, starts)]
        thoughts = rollout(model, prompts, latent_count)
        if diagnose:
            for thought in thoughts:
                thought.retain_grad()
        embeddings = model.get_input_embeddings()(ids.clamp_min(0))
        rows, columns = slots.nonzero(as_tuple=True)
        indices = rows.to(device, non_blocking=True), columns.to(device, non_blocking=True)
        embeddings[indices] = torch.stack(thoughts, dim=1).flatten(0, 1)
        inputs["inputs_embeds"] = embeddings
    else:
        inputs["input_ids"] = ids

    labels = batch["labels"][:, 1:]
    rows, columns = labels.ne(-100).nonzero(as_tuple=True)
    expected = labels[rows, columns].to(device, non_blocking=True)
    indices = rows.to(device, non_blocking=True), columns.to(device, non_blocking=True)
    base = model.get_base_model()
    hidden = base.model(**inputs, use_cache=False).last_hidden_state
    logits = base.lm_head(hidden[indices])
    losses = F.cross_entropy(logits.float(), expected, reduction="none")
    if per_example:
        counts = labels.ne(-100).sum(dim=1)
        losses = losses / counts[rows].to(device, non_blocking=True)
    return losses.sum() / targets, thoughts


@torch.no_grad()
def diagnostics(thoughts):
    states = torch.stack(thoughts)
    norms = states.norm(dim=-1).mean(dim=1)
    cosine = torch.cosine_similarity(states[1:], states[:-1], dim=-1).mean(dim=1)
    gradients = torch.stack([h.grad for h in thoughts]).norm(dim=-1).mean(dim=1)
    for name, values in (("norm", norms), ("adjacent_cosine", cosine), ("grad_norm", gradients)):
        if values.numel():
            print(f"latent_{name}=" + " ".join(f"{v:.5g}" for v in values.tolist()))

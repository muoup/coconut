import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data.dataset import LATENT
from model.cache import cached_forward


def feedback(model, embeddings, positions):
    backbone = model.get_base_model().model
    rows = torch.arange(len(embeddings), device=model.device)
    columns = torch.arange(embeddings.size(1), device=model.device)
    widths = positions.amax(dim=0).tolist()
    positions = positions.to(model.device, non_blocking=True)
    thoughts = []
    for step, width in enumerate(widths):
        ends = positions[:, step]
        mask = columns[:width] < ends[:, None]
        output = backbone(inputs_embeds=embeddings[:, :width], attention_mask=mask.long(), use_cache=False)
        thought = output.last_hidden_state[rows, ends - 1]
        thoughts.append(thought)
        embeddings = embeddings.index_put((rows, ends), thought)
    return embeddings, thoughts


def rollout(model, prompts: list[torch.Tensor], depth: int) -> list[torch.Tensor]:
    inputs = model.get_input_embeddings()(pad_sequence(prompts, batch_first=True))
    lengths = torch.tensor([len(p) for p in prompts])
    positions = lengths[:, None] + torch.arange(depth)
    _, thoughts = feedback(model, F.pad(inputs, (0, 0, 0, depth)), positions)
    return thoughts


def training_loss(model, batch, targets: int, latent_count: int, diagnose: bool = False, *,
                  per_example: bool = False, training_cache: bool = False):
    device = model.device
    base = model.get_base_model()
    ids = batch["input_ids"].to(device, non_blocking=True)
    mask = batch["attention_mask"].to(device, non_blocking=True)
    thoughts = []
    slots = batch["input_ids"] == LATENT
    if not torch.all(slots.sum(dim=1) == latent_count):
        raise ValueError("All examples in a microbatch must share a latent count")
    if latent_count:
        positions = slots.nonzero(as_tuple=True)[1].view(len(ids), latent_count)
        embeddings = model.get_input_embeddings()(ids.clamp_min(0))
        if training_cache:
            hidden, thoughts = cached_forward(base.model, embeddings, positions, mask)
        else:
            embeddings, thoughts = feedback(model, embeddings, positions)
            hidden = base.model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        if diagnose:
            for thought in thoughts:
                thought.retain_grad()
    else:
        hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    labels = batch["labels"][:, 1:]
    rows, columns = labels.ne(-100).nonzero(as_tuple=True)
    expected = labels[rows, columns].to(device, non_blocking=True)
    indices = rows.to(device, non_blocking=True), columns.to(device, non_blocking=True)
    logits = base.lm_head(hidden[indices])
    losses = F.cross_entropy(logits.float(), expected, reduction="none")
    if "loss_weights" in batch:
        weights = batch["loss_weights"][:, 1:][rows, columns]
        losses = losses * weights.to(device, non_blocking=True)
    elif per_example:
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

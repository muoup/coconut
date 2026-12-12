import torch
from torch.nn.utils.rnn import pad_sequence

from data.dataset import LATENT


def rollout(model, prompts: list[torch.Tensor], depth: int) -> list[torch.Tensor]:
    backbone = model.get_base_model().model
    embed = model.get_input_embeddings()
    sequences = [embed(prompt) for prompt in prompts]
    lengths = torch.tensor([len(p) for p in prompts], device=model.device)
    rows = torch.arange(len(prompts), device=model.device)
    thoughts = []
    for step in range(depth):
        inputs = pad_sequence(sequences, batch_first=True)
        mask = torch.arange(inputs.size(1), device=model.device) < lengths[:, None]
        output = backbone(inputs_embeds=inputs, attention_mask=mask.long(), use_cache=False)
        thought = output.last_hidden_state[rows, lengths - 1]
        thoughts.append(thought)
        if step + 1 < depth:
            sequences = [torch.cat((seq, h[None])) for seq, h in zip(sequences, thought)]
            lengths = lengths + 1
    return thoughts


def training_loss(model, batch, targets: int, stage: int, diagnose: bool = False):
    inputs = {key: value.to(model.device) for key, value in batch.items()}
    thoughts = []
    if stage:
        slots = batch["input_ids"] == LATENT
        if not torch.all(slots.sum(dim=1) == stage):
            raise ValueError("Each sequence must have one latent position per removed step")
        starts = slots.int().argmax(dim=1).tolist()
        ids = inputs.pop("input_ids")
        prompts = [row[:start] for row, start in zip(ids, starts)]
        thoughts = rollout(model, prompts, stage)
        if diagnose:
            for thought in thoughts:
                thought.retain_grad()
        embeddings = model.get_input_embeddings()(ids.clamp_min(0))
        embeddings[ids == LATENT] = torch.stack(thoughts, dim=1).flatten(0, 1)
        inputs["inputs_embeds"] = embeddings
    loss = model(**inputs, use_cache=False, num_items_in_batch=targets).loss
    return loss, thoughts


@torch.no_grad()
def diagnostics(thoughts):
    states = torch.stack(thoughts)
    norms = states.norm(dim=-1).mean(dim=1)
    cosine = torch.cosine_similarity(states[1:], states[:-1], dim=-1).mean(dim=1)
    gradients = torch.stack([h.grad for h in thoughts]).norm(dim=-1).mean(dim=1)
    for name, values in (("norm", norms), ("adjacent_cosine", cosine), ("grad_norm", gradients)):
        if values.numel():
            print(f"latent_{name}=" + " ".join(f"{v:.5g}" for v in values.tolist()))

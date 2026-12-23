from dataclasses import dataclass
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class Generation:
    tokens: list[list[int]]
    states: torch.Tensor | None
    positions: int
    times: list[float]


class Decoder:
    def __init__(self, model, prompts, cached):
        self.model = model
        self.cached = cached
        self.cache = None
        self.prefix = None
        self.positions = 0
        ids = pad_sequence(prompts, batch_first=True, padding_side="left")
        lengths = torch.tensor([len(p) for p in prompts], device=model.device)
        self.mask = (torch.arange(ids.size(1), device=model.device) >= ids.size(1) - lengths[:, None]).long()
        self.advance(model.embed(ids))

    def advance(self, embeddings):
        if self.positions:
            extra = self.mask.new_ones(embeddings.shape[:2])
            self.mask = torch.cat((self.mask, extra), dim=1)
        if not self.cached:
            self.prefix = embeddings if self.prefix is None else torch.cat((self.prefix, embeddings), dim=1)
            embeddings = self.prefix
        self.positions += embeddings.size(1)
        positions = self.mask.cumsum(dim=1).sub(1).clamp_min(0)
        output = self.model.backbone(inputs_embeds=embeddings, attention_mask=self.mask,
                                     position_ids=positions[:, -embeddings.size(1):],
                                     cache=self.cache, use_cache=self.cached)
        self.hidden = output.last_hidden_state[:, -1]
        self.cache = output.cache


@torch.inference_mode()
def generate(model, encoder, prompts, layout, limit, *, replacements=None, cached=True, timed=False):
    model.adapter.eval()
    ids = [torch.tensor(encoder.prompt(prompt), device=model.device) for prompt in prompts]
    decoder = Decoder(model, ids, cached)
    thoughts = []
    for index in range(layout.latents):
        if replacements and index in replacements:
            state = replacements[index]
        else:
            state = model.feedback(decoder.hidden)
        thoughts.append(state)
        decoder.advance(state[:, None])
    forced = encoder.pause * layout.slots if layout.pause else []
    if layout.written_from is None:
        forced += encoder.boundary
    if forced:
        tokens = torch.tensor(forced, device=model.device).expand(len(ids), -1)
        decoder.advance(model.embed(tokens))

    outputs = []
    times = []
    finished = torch.zeros(len(ids), device=model.device, dtype=torch.bool)
    for i in range(limit):
        token = model.project(decoder.hidden).argmax(dim=-1)
        outputs.append(token)
        finished |= token.eq(encoder.eos)
        done = finished.all().item()
        if timed:
            times.append(perf_counter())
        if done or i + 1 == limit:
            break
        decoder.advance(model.embed(token[:, None]))
    rows = torch.stack(outputs, dim=1).tolist()
    rows = [r[:r.index(encoder.eos) + 1] if encoder.eos in r else r for r in rows]
    states = torch.stack(thoughts, dim=1) if thoughts else None
    return Generation(rows, states, decoder.positions, times)

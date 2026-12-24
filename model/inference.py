from dataclasses import dataclass
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class Generation:
    tokens: list[list[int]]
    states: torch.Tensor | list[torch.Tensor] | None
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


def generate_adaptive(model, encoder, decoder, layout, limit, *, replacements=None, forced_slots=None, timed=False):
    count = decoder.hidden.size(0)
    dtype = decoder.hidden.dtype
    device = model.device
    boundary = model.embed(torch.tensor(encoder.boundary[0], device=device))
    pad = model.embed(torch.tensor(encoder.eos, device=device))
    if replacements is not None:
        forced_slots = [len(row) for row in replacements]
    phase = ["think" if forced_slots is None or forced_slots[i] else "boundary" for i in range(count)]
    thoughts = [[] for _ in range(count)]
    outputs = [[] for _ in range(count)]
    next_tokens = [encoder.eos] * count
    times = []

    while any(p != "done" for p in phase):
        step = torch.empty((count, decoder.hidden.size(-1)), device=device, dtype=dtype)
        thinking = [i for i, p in enumerate(phase) if p == "think"]
        if thinking:
            if replacements is not None:
                for i in thinking:
                    vec = replacements[i][len(thoughts[i])].to(device=device, dtype=dtype)
                    thoughts[i].append(vec)
                    step[i] = vec
            else:
                vectors = model.feedback(decoder.hidden[thinking])
                for row, vec in zip(thinking, vectors, strict=True):
                    thoughts[row].append(vec)
                    step[row] = vec
        answering = [i for i, p in enumerate(phase) if p == "answer"]
        if answering:
            embeds = model.embed(torch.tensor([next_tokens[i] for i in answering], device=device))
            for row, vec in zip(answering, embeds, strict=True):
                step[row] = vec
        for i, p in enumerate(phase):
            if p == "boundary":
                step[i] = boundary
            elif p == "done":
                step[i] = pad

        decoder.advance(step[:, None])

        if thinking:
            if forced_slots is not None:
                for i in thinking:
                    if len(thoughts[i]) == forced_slots[i]:
                        phase[i] = "boundary"
            else:
                logits = (model.feedback.stop_logit(decoder.hidden[thinking]).tolist()
                          if model.feedback.stopper is not None else None)
                for pos, i in enumerate(thinking):
                    used = len(thoughts[i])
                    halt = used >= layout.max_slots or (
                        used >= layout.min_slots and logits is not None and logits[pos] >= 0.0
                    )
                    if halt:
                        phase[i] = "boundary"

        predict = [i for i, p in enumerate(phase) if p in ("boundary", "answer") and i not in thinking]
        if predict:
            tokens = model.project(decoder.hidden[predict]).argmax(dim=-1).tolist()
            now = perf_counter() if timed else 0.0
            for i, token in zip(predict, tokens, strict=True):
                outputs[i].append(token)
                if timed and i == 0:
                    times.append(now)
                if token == encoder.eos or len(outputs[i]) == limit:
                    phase[i] = "done"
                else:
                    phase[i] = "answer"
                    next_tokens[i] = token

    empty = decoder.hidden.new_empty((0, decoder.hidden.size(-1)))
    states = [torch.stack(row) if row else empty for row in thoughts]
    return Generation(outputs, states, decoder.positions, times)


@torch.inference_mode()
def generate(model, encoder, prompts, layout, limit, *, replacements=None, forced_slots=None, cached=True, timed=False):
    if forced_slots is not None:
        if not layout.adaptive or replacements is not None or len(forced_slots) != len(prompts):
            raise ValueError("Provide one forced length per adaptive prompt without replacements")
        if any(not isinstance(k, int) or not layout.min_slots <= k <= layout.max_slots for k in forced_slots):
            raise ValueError("Invalid forced latent length")
    model.adapter.eval()
    ids = [torch.tensor(encoder.prompt(prompt), device=model.device) for prompt in prompts]
    decoder = Decoder(model, ids, cached)
    if layout.adaptive or isinstance(replacements, list):
        return generate_adaptive(model, encoder, decoder, layout, limit,
                                 replacements=replacements if isinstance(replacements, list) else None,
                                 forced_slots=forced_slots, timed=timed)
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

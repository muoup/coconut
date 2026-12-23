import math

import torch
from torch import nn
from torch.nn import functional as F


class Feedback(nn.Module):
    def __init__(self, scale=None, hidden_size=None):
        super().__init__()
        self.scale = scale
        self.gate = None
        if hidden_size:
            if not scale or scale <= 0:
                raise ValueError("Learned feedback requires a positive embedding norm")
            self.gate = nn.Linear(hidden_size, 1, dtype=torch.float32)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(0.15 / 0.85))

    def mixing(self, direction):
        return self.gate(direction * math.sqrt(direction.size(-1))).sigmoid()

    def forward(self, hidden):
        if self.scale is None:
            return hidden
        direction = F.normalize(hidden.float(), dim=-1)
        scale = self.scale
        if self.gate is not None:
            norm = hidden.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
            scale = scale * (norm / scale).pow(self.mixing(direction))
        return (direction * scale).to(hidden.dtype)

    @classmethod
    @torch.no_grad()
    def calibrated(cls, model, encoder, examples, learned=False):
        ids = [i for e in examples for step in e.steps for i in encoder.tokens(step.text)]
        if not ids:
            ids = [i for e in examples for i in encoder.prompt(e.prompt)]
        vectors = model.embed(torch.tensor(ids, device=model.device))
        scale = vectors.float().norm(dim=-1).median().item()
        return cls(scale, vectors.size(-1) if learned else None).to(model.device)

import math

import torch
from torch import nn
from torch.nn import functional as F


def _clamp_grad(max_norm):
    def hook(grad):
        norm = grad.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (grad.float() * (max_norm / norm).clamp_max(1.0)).to(grad.dtype)
    return hook


class Feedback(nn.Module):
    def __init__(self, scale=None, hidden_size=None, *, max_gate=0.4, gate=True, halting=False,
                 latent_grad_clip=None):
        super().__init__()
        self.scale = scale
        self.max_gate = max_gate
        self.latent_grad_clip = latent_grad_clip
        self.gate = None
        self.stopper = None
        if hidden_size:
            if not scale or scale <= 0:
                raise ValueError("Learned feedback requires a positive embedding norm")
            if not 0 < max_gate <= 1:
                raise ValueError("Max gate must be in (0, 1]")
            if gate:
                self.gate = nn.Linear(hidden_size, 1, dtype=torch.float32)
                nn.init.zeros_(self.gate.weight)
                initial = min(0.15 / max_gate, 0.99)
                nn.init.constant_(self.gate.bias, math.log(initial / (1 - initial)))
            if halting:
                self.stopper = nn.Linear(hidden_size, 1, dtype=torch.float32)
                nn.init.zeros_(self.stopper.weight)
                nn.init.constant_(self.stopper.bias, -1.0)

    def mixing(self, direction):
        return self.max_gate * self.gate(direction).sigmoid()

    def stop_logit(self, hidden):
        return self.stopper(F.normalize(hidden.float(), dim=-1)).squeeze(-1)

    def forward(self, hidden):
        if self.scale is None:
            out = hidden
        else:
            direction = F.normalize(hidden.float(), dim=-1)
            scale = self.scale
            if self.gate is not None:
                norm = hidden.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
                scale = scale * (norm / scale).pow(self.mixing(direction))
            out = (direction * scale).to(hidden.dtype)
        if self.latent_grad_clip and out.requires_grad:
            out.register_hook(_clamp_grad(self.latent_grad_clip))
        return out

    @classmethod
    @torch.no_grad()
    def calibrated(cls, model, encoder, examples, learned=False, *, max_gate=0.4, halting=False,
                   latent_grad_clip=None):
        ids = [i for e in examples for step in e.steps for i in encoder.tokens(step.text)]
        if not ids:
            ids = [i for e in examples for i in encoder.prompt(e.prompt)]
        vectors = model.embed(torch.tensor(ids, device=model.device))
        scale = vectors.float().norm(dim=-1).median().item()
        size = vectors.size(-1) if (learned or halting) else None
        return cls(scale, size, max_gate=max_gate, gate=learned, halting=halting,
                   latent_grad_clip=latent_grad_clip).to(model.device)

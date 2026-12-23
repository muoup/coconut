import torch
from torch import nn
from torch.nn import functional as F


class Feedback(nn.Module):
    def __init__(self, scale=None):
        super().__init__()
        self.scale = scale

    def forward(self, hidden):
        if self.scale is None:
            return hidden
        return (F.normalize(hidden.float(), dim=-1) * self.scale).to(hidden.dtype)

    @classmethod
    @torch.no_grad()
    def calibrated(cls, model, encoder, examples):
        ids = [i for e in examples for step in e.steps for i in encoder.tokens(step.text)]
        if not ids:
            ids = [i for e in examples for i in encoder.prompt(e.prompt)]
        vectors = model.embed(torch.tensor(ids, device=model.device))
        return cls(vectors.float().norm(dim=-1).median().item())

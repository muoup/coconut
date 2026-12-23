import torch

from reasoning.coconut import diagnostics, training_loss
from reasoning.layout import IGNORE


class Trainer:
    def __init__(self, model, learning_rate, cached=True):
        self.model = model
        self.parameters = [p for p in model.adapter.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=learning_rate, fused=model.device.type == "cuda")
        self.cached = cached

    def step(self, batches, diagnose=False):
        self.model.adapter.train()
        targets = sum(batch["labels"].ne(IGNORE).sum().item() for batch in batches)
        self.optimizer.zero_grad(set_to_none=True)
        total = 0
        metrics = {}
        for batch in batches:
            loss, thoughts = training_loss(self.model, batch, targets, cached=self.cached, diagnose=diagnose)
            loss.backward()
            total += loss.detach()
            if diagnose and thoughts:
                metrics.update(diagnostics(torch.stack(thoughts, dim=1)))
                metrics["latent_grad_norm"] = [h.grad.float().norm(dim=-1).mean().item() for h in thoughts]
                diagnose = False
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return dict(loss=total.item(), grad_norm=norm.item(), targets=targets, **metrics)

from contextlib import contextmanager

import torch

from reasoning.coconut import diagnostics, training_loss
from reasoning.layout import IGNORE


@contextmanager
def gate_metrics(gate, metrics):
    if gate is None:
        yield
        return
    samples = []

    def record(module, inputs, output):
        samples.append(output.detach().sigmoid())

    with gate.register_forward_hook(record):
        yield
    if samples:
        values = torch.cat(samples)
        grad = torch.cat([p.grad.flatten() for p in gate.parameters()])
        metrics.update(gate_mean=values.mean().item(), gate_std=values.std(unbiased=False).item(),
                       gate_grad_norm=grad.norm().item())


class Trainer:
    def __init__(self, model, learning_rate, cached=True, *, gate_lr=None, alignment_weight=0.0):
        self.model = model
        adapter = [p for p in model.adapter.parameters() if p.requires_grad]
        groups = [dict(params=adapter, lr=learning_rate)]
        self.gate = model.feedback.gate
        if self.gate is not None:
            groups.append(dict(params=list(self.gate.parameters()), lr=gate_lr or learning_rate, weight_decay=0.0))
        self.parameters = [param for group in groups for param in group["params"]]
        self.optimizer = torch.optim.AdamW(groups, fused=model.device.type == "cuda")
        self.cached = cached
        self.alignment_weight = alignment_weight

    def step(self, batches, diagnose=False):
        self.model.adapter.train()
        targets = sum(batch["labels"].ne(IGNORE).sum().item() for batch in batches)
        examples = sum(len(batch["labels"]) for batch in batches)
        self.optimizer.zero_grad(set_to_none=True)
        total = 0
        alignment_loss = 0
        metrics = {}
        with gate_metrics(self.gate, metrics):
            for batch in batches:
                ce, thoughts, alignment = training_loss(self.model, batch, targets, cached=self.cached,
                                                        diagnose=diagnose)
                loss = ce
                if self.alignment_weight:
                    distance = alignment.sum() / examples
                    alignment_loss += distance.detach()
                    loss = ce + self.alignment_weight * distance
                loss.backward()
                total += loss.detach()
                if diagnose and thoughts:
                    metrics.update(diagnostics(torch.stack(thoughts, dim=1)))
                    metrics["latent_grad_norm"] = [h.grad.float().norm(dim=-1).mean().item() for h in thoughts]
                    diagnose = False
        if self.alignment_weight:
            metrics.update(answer_ce=(total - self.alignment_weight * alignment_loss).item(),
                           alignment_loss=alignment_loss.item())
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return dict(loss=total.item(), grad_norm=norm.item(), targets=targets, **metrics)

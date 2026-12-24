import math
from contextlib import contextmanager

import torch

from reasoning.coconut import diagnostics, training_loss
from reasoning.layout import IGNORE


@contextmanager
def gate_metrics(feedback, metrics):
    gate = feedback.gate
    stopper = feedback.stopper
    if gate is None and stopper is None:
        yield
        return
    samples = []

    def record(module, inputs, output):
        samples.append(output.detach().sigmoid() * feedback.max_gate)

    if gate is not None:
        with gate.register_forward_hook(record):
            yield
    else:
        yield
    if samples:
        values = torch.cat(samples)
        grad = torch.cat([p.grad.flatten() for p in gate.parameters()])
        metrics.update(gate_mean=values.mean().item(), gate_std=values.std(unbiased=False).item(),
                       gate_grad_norm=grad.norm().item())
    if stopper is not None:
        grads = [p.grad.flatten() for p in stopper.parameters() if p.grad is not None]
        if grads:
            metrics["stop_grad_norm"] = torch.cat(grads).norm().item()


def cosine_warmup(warmup, total_steps, min_ratio=0.1):
    def factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        if total_steps <= warmup:
            return 1.0
        progress = min(1.0, (step + 1 - warmup) / (total_steps - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return factor


class Trainer:
    def __init__(self, model, learning_rate, cached=True, *, gate_lr=None, alignment_weight=0.0,
                 kl_weight=0.0, kl_temperature=2.0, stop_weight=0.0, warmup=0, total_steps=0):
        self.model = model
        self.adapter_params = [p for p in model.adapter.parameters() if p.requires_grad]
        groups = [dict(params=self.adapter_params, lr=learning_rate)]
        self.gate_params = list(model.feedback.gate.parameters()) if model.feedback.gate is not None else []
        self.stopper_params = list(model.feedback.stopper.parameters()) if model.feedback.stopper is not None else []
        self.feedback_params = self.gate_params + self.stopper_params
        if self.feedback_params:
            groups.append(dict(params=self.feedback_params, lr=gate_lr or learning_rate, weight_decay=0.0))
        self.parameters = [param for group in groups for param in group["params"]]
        self.optimizer = torch.optim.AdamW(groups, fused=model.device.type == "cuda")
        self.scheduler = (torch.optim.lr_scheduler.LambdaLR(self.optimizer, cosine_warmup(warmup, total_steps))
                          if warmup or total_steps else None)
        self.cached = cached
        self.alignment_weight = alignment_weight
        self.kl_weight = kl_weight
        self.kl_temperature = kl_temperature
        self.stop_weight = stop_weight

    def step(self, batches, diagnose=False):
        self.model.adapter.train()
        targets = sum(batch["labels"].ne(IGNORE).sum().item() for batch in batches)
        examples = sum(len(batch["labels"]) for batch in batches)
        self.optimizer.zero_grad(set_to_none=True)
        total = 0
        answer_ce = 0
        alignment_loss = 0
        kl_loss = 0
        stop_loss = 0
        metrics = {}
        with gate_metrics(self.model.feedback, metrics):
            for batch in batches:
                result = training_loss(self.model, batch, targets, cached=self.cached,
                                       diagnose=diagnose, temperature=self.kl_temperature)
                loss = result.ce
                answer_ce += result.ce.detach()
                if self.alignment_weight and result.alignment is not None:
                    distance = result.alignment.sum() / examples
                    alignment_loss += distance.detach()
                    loss = loss + self.alignment_weight * distance
                if self.kl_weight and result.kl is not None:
                    kl_loss += result.kl.detach()
                    loss = loss + self.kl_weight * result.kl
                if self.stop_weight and result.stop is not None:
                    halting = result.stop.sum() / examples
                    stop_loss += halting.detach()
                    loss = loss + self.stop_weight * halting
                loss.backward()
                total += loss.detach()
                if diagnose and result.thoughts:
                    metrics.update(diagnostics(torch.stack(result.thoughts, dim=1)))
                    metrics["latent_grad_norm"] = [h.grad.float().norm(dim=-1).mean().item() for h in result.thoughts]
                    diagnose = False
        if self.alignment_weight or self.kl_weight or self.stop_weight:
            metrics["answer_ce"] = answer_ce.item()
        if self.alignment_weight:
            metrics["alignment_loss"] = alignment_loss.item()
        if self.kl_weight:
            metrics["kl_loss"] = kl_loss.item()
        if self.stop_weight:
            metrics["stop_loss"] = stop_loss.item()
        if self.scheduler is not None:
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
        norm = torch.nn.utils.clip_grad_norm_(self.adapter_params, 1.0, error_if_nonfinite=True)
        if self.gate_params:
            torch.nn.utils.clip_grad_norm_(self.gate_params, 1.0, error_if_nonfinite=True)
        if self.stopper_params:
            torch.nn.utils.clip_grad_norm_(self.stopper_params, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return dict(loss=total.item(), grad_norm=norm.item(), targets=targets, **metrics)

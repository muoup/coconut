from itertools import islice
from time import perf_counter

import torch

from data.dataset import LATENT
from model.coconut import diagnostics, training_loss


def train(model, batches, accumulation: int, learning_rate: float, *, per_example=False,
          optimizer=None, offset=0, training_cache=False):
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if optimizer is None:
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    device = model.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = perf_counter()
    tokens = 0
    diagnosed = False
    batches = iter(batches)
    step = offset
    while group := list(islice(batches, accumulation)):
        step += 1
        if len(group) != accumulation:
            raise ValueError("Incomplete gradient accumulation group")
        if per_example:
            targets = sum(len(batch["labels"]) for batch in group)
        else:
            targets = sum(batch["labels"].ne(-100).sum().item() for batch in group)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch in group:
            tokens += batch["attention_mask"].sum().item()
            latent_count = batch["input_ids"][0].eq(LATENT).sum().item()
            diagnose = latent_count > 0 and not diagnosed
            loss, thoughts = training_loss(model, batch, targets, latent_count, diagnose,
                                           per_example=per_example, training_cache=training_cache)
            loss.backward()
            if diagnose:
                diagnostics(thoughts)
                diagnosed = True
            loss_sum += loss.detach()

        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == offset + 1 or step % 10 == 0:
            print(f"step={step} loss={loss_sum.item():.4f} grad_norm={norm.item():.4f}")

    if step > offset + 1 and step % 10:
        print(f"step={step} loss={loss_sum.item():.4f} grad_norm={norm.item():.4f}")
    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    duration = perf_counter() - start
    print(f"training={duration:.1f}s tokens/s={tokens / duration:.1f}")

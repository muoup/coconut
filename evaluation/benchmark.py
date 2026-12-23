from statistics import mean, median
from time import perf_counter

import torch

from model.inference import generate


def benchmark(model, encoder, prompts, layout, limit):
    cuda = model.device.type == "cuda"
    generate(model, encoder, prompts[:1], layout, limit)
    if cuda:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    latencies = []
    first = []
    positions = []
    for prompt in prompts:
        start = perf_counter()
        output = generate(model, encoder, [prompt], layout, limit, timed=True)
        if cuda:
            torch.cuda.synchronize()
        latencies.append((perf_counter() - start) * 1000)
        tokens = output.tokens[0]
        positions.append(output.positions)
        index = 0
        if layout.written_from is not None:
            if encoder.boundary[0] not in tokens:
                continue
            index = tokens.index(encoder.boundary[0]) + 1
        if index < len(tokens) and tokens[index] != encoder.eos:
            first.append((output.times[index] - start) * 1000)
    params = list(model.adapter.parameters())
    return dict(batch_size=1, examples=len(prompts), median_latency_ms=median(latencies),
                median_first_answer_ms=median(first) if first else None, answers_started=len(first),
                mean_layer_positions=mean(positions) * model.backbone.config.num_hidden_layers,
                extra_peak_bytes=torch.cuda.max_memory_allocated() - baseline if cuda else None,
                parameter_bytes=sum(p.numel() * p.element_size() for p in params),
                parameters=sum(p.numel() for p in params), trainable=sum(p.numel() for p in params if p.requires_grad))

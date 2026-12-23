import torch
from torch.nn import functional as F
from transformers import DynamicCache


class Lfm3TrainingCache(DynamicCache):
    def __init__(self, config, device):
        super().__init__()
        self.tails = {}
        self.history = torch.arange(config.conv_L_cache - 1, device=device)
        self.tail_indices = None

    def begin_chunk(self, width, lengths):
        self.tail_indices = None if width == 1 else lengths[:, None] + self.history

    def get_conv_state(self, layer_idx, state_idx=0):
        return None

    def update_conv_state(self, states, layer_idx, state_idx=0, *, conv_kernel_size):
        key = layer_idx, state_idx
        history = conv_kernel_size - 1
        if not history:
            return states
        if key in self.tails:
            states = torch.cat((self.tails[key], states), dim=-1)
        else:
            states = F.pad(states, (history, 0))
        if self.tail_indices is None:
            self.tails[key] = states[:, :, -history:]
        else:
            indices = self.tail_indices[:, None, :].expand(-1, states.size(1), -1)
            self.tails[key] = states.gather(2, indices)
        return states


def chunk_layout(positions, size, device):
    bounds = F.pad(positions, (1, 0))
    lengths = F.pad(bounds, (0, 1), value=size).diff(dim=1)
    widths = lengths.amax(dim=0).tolist()
    valid = torch.cat([torch.arange(w) < n[:, None] for w, n in zip(widths, lengths.T)], dim=1)
    unpack = valid.nonzero(as_tuple=True)[1].view(len(positions), size)
    return (widths, lengths.to(device, non_blocking=True), valid.to(device, non_blocking=True),
            unpack.to(device, non_blocking=True))


def chunk_masks(columns, active, start, end, window, dtype):
    distance = columns[:, start:end, None] - columns[:, None, :end]
    allowed = (distance >= 0) & active[:, None, :end]
    minimum = torch.finfo(dtype).min
    full = torch.zeros_like(distance, dtype=dtype).masked_fill_(~allowed, minimum)
    sliding = full if end <= window else full.masked_fill(distance >= window, minimum)
    return {"full_attention": full[:, None], "sliding_attention": sliding[:, None],
            "conv": active[:, start:end]}


def cached_forward(backbone, embeddings, positions, attention_mask, feedback):
    config = backbone.config
    if config.model_type != "lfm3" or config._attn_implementation not in ("sdpa", "eager"):
        raise ValueError("Training cache requires LFM3 with SDPA or eager attention")

    device = embeddings.device
    widths, lengths, valid, unpack = chunk_layout(positions, embeddings.size(1), device)
    columns = valid.long().cumsum(1) - 1
    active = valid & attention_mask.gather(1, columns).bool()
    rows = torch.arange(len(embeddings), device=device)
    inputs = embeddings[rows[:, None], columns]
    cache = Lfm3TrainingCache(config, device)
    thoughts = []
    outputs = []
    start = 0
    for i, width in enumerate(widths):
        end = start + width
        chunk = inputs[:, start:end]
        if thoughts:
            chunk = torch.cat((thoughts[-1][:, None], chunk[:, 1:]), dim=1)
        masks = chunk_masks(columns, active, start, end, config.sliding_window, embeddings.dtype)
        cache.begin_chunk(width, lengths[:, i])
        output = backbone(inputs_embeds=chunk, position_ids=columns[:, start:end],
                          attention_mask=masks, cache=cache, use_cache=True).last_hidden_state
        outputs.append(output)
        if i < positions.size(1):
            thoughts.append(feedback(output[rows, lengths[:, i] - 1]))
        start = end
    return torch.cat(outputs, dim=1)[rows[:, None], unpack], thoughts

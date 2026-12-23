from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


LATENT = -1
IGNORE = -100


@dataclass(frozen=True)
class Layout:
    slots: int = 0
    written_from: int | None = None
    pause: bool = False

    def __post_init__(self):
        if self.slots < 0 or self.written_from is not None and self.written_from < 0:
            raise ValueError("Negative reasoning span")

    @property
    def latents(self):
        return 0 if self.pause else self.slots

    def trace(self, example):
        if self.written_from is None:
            return ""
        return "".join(s.text for s in example.steps[self.written_from:])


class Encoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.eos = tokenizer.eos_token_id
        self.boundary = self.tokens("</think>")
        self.pause = self.tokens(".")
        if len(self.pause) != 1 or len(self.boundary) != 1:
            raise ValueError("Expected single pause and end-of-thought tokens")

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prompt(self, prompt):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, enable_thinking=True, return_dict=False,
        )

    def answer(self, example):
        return self.tokens(" " + example.answer) + [self.eos]

    def encode(self, example, layout):
        slots = self.pause if layout.pause else [LATENT]
        prefix = self.prompt(example.prompt) + slots * layout.slots
        written = self.tokens(layout.trace(example))
        if layout.written_from is not None and not written:
            raise ValueError("Written layout requires a nonempty continuation")
        if written:
            written += self.boundary
        else:
            prefix += self.boundary
        targets = written + self.answer(example)
        return torch.tensor(prefix + targets), torch.tensor([IGNORE] * len(prefix) + targets)

    def teacher(self, example):
        trace = self.tokens(Layout(written_from=0).trace(example))
        if not trace:
            raise ValueError("Distillation requires intermediate steps")
        return torch.tensor(self.prompt(example.prompt) + trace + self.boundary)

    def batch(self, examples, layout, *, distill=False):
        rows = [self.encode(example, layout) for example in examples]
        pad = self.tokenizer.pad_token_id
        batch = collate(rows, pad)
        if distill:
            prefixes = [self.teacher(example) for example in examples]
            batch["teacher_ids"] = pad_sequence(prefixes, batch_first=True, padding_value=pad)
            batch["teacher_lengths"] = torch.tensor([len(p) for p in prefixes])
        return batch


def collate(rows, pad_id):
    sequences, labels = zip(*rows)
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(s) for s in sequences])
    return {
        "input_ids": ids,
        "attention_mask": (torch.arange(ids.size(1)) < lengths[:, None]).long(),
        "labels": pad_sequence(labels, batch_first=True, padding_value=IGNORE),
    }

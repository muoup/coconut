import math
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
    compression: int = 0
    min_slots: int = 1
    max_slots: int = 64

    def __post_init__(self):
        if self.slots < 0 or self.written_from is not None and self.written_from < 0:
            raise ValueError("Negative reasoning span")
        if self.compression < 0 or self.min_slots < 1 or self.max_slots < self.min_slots:
            raise ValueError("Invalid adaptive layout bounds")
        if self.compression and (self.slots or self.pause or self.written_from is not None):
            raise ValueError("Adaptive layout requires slots=0, pause=False and no written continuation")

    @property
    def adaptive(self):
        return self.compression > 0

    @property
    def latents(self):
        if self.adaptive:
            return self.max_slots
        return 0 if self.pause else self.slots

    def trace(self, example):
        if self.written_from is None:
            return ""
        return "".join(s.text for s in example.steps[self.written_from:])

    def required_slots(self, example, encoder):
        if not self.adaptive:
            return self.slots
        tokens = len(encoder.tokens(Layout(written_from=0).trace(example)))
        if not tokens:
            raise ValueError("Adaptive layout requires intermediate steps")
        return max(self.min_slots, math.ceil(tokens / self.compression))

    def target_slots(self, example, encoder):
        if not self.adaptive:
            return self.slots
        return min(self.max_slots, self.required_slots(example, encoder))


class Encoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.answer_prefix = ""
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
        return self.tokens(self.answer_prefix + example.answer) + [self.eos]

    def encode(self, example, layout, *, slots=None):
        count = layout.target_slots(example, self) if slots is None else slots
        markers = self.pause if layout.pause else [LATENT]
        prefix = self.prompt(example.prompt) + markers * count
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

    def teacher_answer(self, example):
        prefix = self.teacher(example).tolist()
        answer = self.answer(example)
        return torch.tensor(prefix + answer), torch.tensor([IGNORE] * len(prefix) + answer)

    def batch(self, examples, layout, *, distill=False, slots=None):
        if isinstance(slots, int):
            counts = [slots] * len(examples)
        elif slots is None:
            counts = [None] * len(examples)
        else:
            counts = list(slots)
        rows = [self.encode(example, layout, slots=count) for example, count in zip(examples, counts, strict=True)]
        pad = self.tokenizer.pad_token_id
        batch = collate(rows, pad)
        if distill == "kl":
            teacher = collate([self.teacher_answer(example) for example in examples], pad)
            batch["teacher_ids"] = teacher["input_ids"]
            batch["teacher_mask"] = teacher["attention_mask"]
            batch["teacher_labels"] = teacher["labels"]
        elif distill:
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

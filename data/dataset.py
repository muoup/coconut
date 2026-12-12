import torch
from torch.nn.utils.rnn import pad_sequence

from data.arithmetic import Example


LATENT = -1


def answer_prefix(tokenizer) -> list[int]:
    return tokenizer.encode("</think>Answer: ", add_special_tokens=False)


def prompt_ids(tokenizer, prompt: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=False,
    )


def encode(tokenizer, example: Example, stage: int | tuple[int, ...] | None = None, *,
           latents_per_step: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = prompt_ids(tokenizer, example.prompt)
    if stage is None:
        user = {"role": "user", "content": example.prompt}
        assistant = {
            "role": "assistant",
            "thinking": "\n".join(map(str, example.steps)),
            "content": example.answer,
        }
        tokens = tokenizer.apply_chat_template([user, assistant], return_dict=False)
        if tokens[: len(prefix)] != prefix:
            raise ValueError("Training and generation prefixes differ")
        end = tokens.index(tokenizer.eos_token_id, len(prefix)) + 1
        return torch.tensor(tokens[:end]), torch.tensor([-100] * len(prefix) + tokens[len(prefix):end])

    depth = len(example.steps)
    if isinstance(stage, int):
        if not 0 <= stage <= depth:
            raise ValueError("Stage exceeds available reasoning steps")
        stage = tuple(range(stage))
    hidden = set(stage)
    if len(hidden) != len(stage) or not hidden.issubset(range(depth)):
        raise ValueError("Hidden steps must be distinct zero-based equation indices")
    if latents_per_step < 1:
        raise ValueError("Latents per step must be positive")

    tokens = list(prefix)
    labels = [-100] * len(tokens)
    for i, step in enumerate(example.steps):
        if i in hidden:
            tokens.extend([LATENT] * latents_per_step)
            labels.extend([-100] * latents_per_step)
        else:
            text = str(step) + ("\n" if i + 1 < depth else "")
            written = tokenizer.encode(text, add_special_tokens=False)
            tokens.extend(written)
            labels.extend(written)

    boundary = answer_prefix(tokenizer)
    answer = tokenizer.encode(example.answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    tokens.extend(boundary + answer)
    labels.extend([-100] * len(boundary) if depth - 1 in hidden else boundary)
    labels.extend(answer)
    return torch.tensor(tokens), torch.tensor(labels)


def collate(rows, pad_id: int) -> dict[str, torch.Tensor]:
    sequences, labels = zip(*rows)
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    return {
        "input_ids": ids,
        "attention_mask": ids.ne(pad_id).long(),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }

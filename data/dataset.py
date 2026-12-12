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


def encode(tokenizer, example: Example, stage: int | None = None, *,
           latents_per_step: int = 1) -> tuple[torch.Tensor, int]:
    prefix = prompt_ids(tokenizer, example.prompt)
    if stage is not None:
        if not 0 <= stage <= len(example.steps):
            raise ValueError("Stage exceeds available reasoning steps")
        if latents_per_step < 1:
            raise ValueError("Latents per step must be positive")
        prefix += [LATENT] * (stage * latents_per_step)
        steps = "\n".join(example.steps[stage:])
        reasoning = tokenizer.encode(steps, add_special_tokens=False)
        boundary = answer_prefix(tokenizer)
        answer = tokenizer.encode(example.answer, add_special_tokens=False)
        tokens = prefix + reasoning + boundary + answer + [tokenizer.eos_token_id]
        start = len(prefix) if steps else len(prefix) + len(boundary)
        return torch.tensor(tokens), start

    user = {"role": "user", "content": example.prompt}
    assistant = {
        "role": "assistant",
        "thinking": "\n".join(example.steps),
        "content": example.answer,
    }
    tokens = tokenizer.apply_chat_template([user, assistant], return_dict=False)
    if tokens[: len(prefix)] != prefix:
        raise ValueError("Training and generation prefixes differ")
    end = tokens.index(tokenizer.eos_token_id, len(prefix))
    return torch.tensor(tokens[: end + 1]), len(prefix)


def collate(rows, pad_id: int) -> dict[str, torch.Tensor]:
    sequences, starts = zip(*rows)
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    mask = ids.ne(pad_id)
    prompt = torch.arange(ids.size(1)) < torch.tensor(starts)[:, None]
    return {
        "input_ids": ids,
        "attention_mask": mask.long(),
        "labels": ids.masked_fill(prompt | ~mask, -100),
    }

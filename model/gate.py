import re
from collections import defaultdict

import torch

from data.dataset import prompt_ids
from model.coconut import rollout
from model.inference import generate, prefix_embeddings


def numeric_answer(text):
    text = text.strip()
    if re.fullmatch(r"-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", text):
        return int(text.replace(",", ""))
    return None


@torch.inference_mode()
def gate_predictions(model, tokenizer, examples, latents_per_step, limit):
    groups = defaultdict(list)
    for example in examples:
        groups[len(example.steps)].append(example)
    predictions = []
    was_training = model.training
    model.eval()
    try:
        for depth, group in groups.items():
            prompts = [torch.tensor(prompt_ids(tokenizer, e.prompt), device=model.device) for e in group]
            thoughts = rollout(model, prompts, depth * latents_per_step)
            prefixes = [prefix_embeddings(model, tokenizer, prompt, states, force_answer=True)
                        for prompt, states in zip(prompts, torch.stack(thoughts, dim=1))]
            outputs = generate(model, tokenizer, prefixes, limit)
            for example, output in zip(group, outputs, strict=True):
                eos = bool(output) and output[-1] == tokenizer.eos_token_id
                text = tokenizer.decode(output[:-1] if eos else output, skip_special_tokens=False)
                correct = eos and numeric_answer(text) == int(example.answer)
                predictions.append(dict(prompt=example.prompt, answer=example.answer, generated=text,
                                        eos=eos, correct=correct))
    finally:
        model.train(was_training)
    return predictions

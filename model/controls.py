import torch
from torch.nn.utils.rnn import pad_sequence

from data.arithmetic import DEPTH
from data.dataset import prompt_ids
from model.coconut import rollout
from model.gate import numeric_answer
from model.inference import generate, padded_prefixes, prefix_embeddings


@torch.inference_mode()
def compare(model, tokenizer, examples, *, direct_only=False, max_new_tokens: int = 8,
            batch_size: int = 1, recovery: bool = False, max_digits: int | None = None,
            latents_per_step: int = 1):
    if not direct_only and len(examples) < 2:
        raise ValueError("Shuffling requires at least two evaluation prompts")
    model.eval()
    prompts = [
        torch.tensor(prompt_ids(tokenizer, example.prompt), device=model.device)
        for example in examples
    ]
    controls = {"direct": [None] * len(prompts)}
    if not direct_only:
        states = []
        for start in range(0, len(prompts), batch_size):
            thoughts = rollout(model, prompts[start:start + batch_size], DEPTH * latents_per_step)
            states.extend(torch.stack(thoughts, dim=1).unbind())
        controls["continuous"] = states
        controls["zeroed"] = [torch.zeros_like(state) for state in states]
        controls["shuffled"] = states[1:] + states[:1]

    expected = [
        torch.tensor(tokenizer.encode(e.answer, add_special_tokens=False) + [tokenizer.eos_token_id],
                     device=model.device) for e in examples
    ]
    within = set()
    if max_digits is not None:
        within = {e.prompt for e in examples if all(step.max_digits <= max_digits for step in e.steps)}
    for name, histories in controls.items():
        correct = invalid = within_correct = numeric_correct = 0
        probabilities = []
        for start in range(0, len(prompts), batch_size):
            group = slice(start, start + batch_size)
            prefixes = [prefix_embeddings(model, tokenizer, prompt, history, force_answer=True)
                        for prompt, history in zip(prompts[group], histories[group])]
            probabilities.append(answer_probabilities(model, prefixes, expected[group]))
            outputs = generate(model, tokenizer, prefixes, max_new_tokens)
            for output, example in zip(outputs, examples[group]):
                text = tokenizer.decode(output[:-1], skip_special_tokens=False)
                complete = bool(output) and output[-1] == tokenizer.eos_token_id
                if complete and numeric_answer(text) == int(example.answer):
                    numeric_correct += 1
                if not complete or not text.removeprefix("-").isdigit():
                    invalid += 1
                elif text == example.answer:
                    correct += 1
                    if example.prompt in within:
                        within_correct += 1
        probability = torch.cat(probabilities).mean().item()
        breakdown = f" numeric_match={numeric_correct}/{len(examples)}"
        if within:
            breakdown += f" within_cap={within_correct}/{len(within)}"
        if max_digits is not None and len(within) < len(examples):
            breakdown += f" above_cap={correct - within_correct}/{len(examples) - len(within)}"
        print(f"{name}: exact_match={correct}/{len(examples)} invalid={invalid} "
              f"mean_answer_probability={probability:.5g}{breakdown}")

    if recovery:
        for name, histories in controls.items():
            for hidden in ([0] if name == "direct" else range(1, DEPTH)):
                prefixes = [prefix_embeddings(model, tokenizer, prompt, history[:hidden * latents_per_step] if hidden else None)
                            for prompt, history in zip(prompts, histories)]
                recover(model, tokenizer, examples, prefixes, batch_size, hidden,
                        "explicit" if hidden == 0 else name)


def answer_probabilities(model, prefixes, expected):
    prefix, mask = padded_prefixes(prefixes)
    targets = pad_sequence(expected, batch_first=True, padding_value=-100)
    suffix = model.get_input_embeddings()(targets[:, :-1].clamp_min(0))
    inputs = torch.cat((prefix, suffix), dim=1)
    mask = torch.cat((mask, targets[:, :-1].ne(-100)), dim=1)
    logits = model(inputs_embeds=inputs, attention_mask=mask, logits_to_keep=targets.size(1),
                   use_cache=False).logits
    losses = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
    return (-losses.sum(dim=1)).exp()


def recover(model, tokenizer, examples, prefixes, batch_size, hidden, name):
    accumulators = equations = answers = 0
    for start in range(0, len(prefixes), batch_size):
        group = slice(start, start + batch_size)
        outputs = generate(model, tokenizer, prefixes[group], 24 if hidden else 128)
        for output, example in zip(outputs, examples[group]):
            complete = bool(output) and output[-1] == tokenizer.eos_token_id
            text = tokenizer.decode(output[:-1] if complete else output, skip_special_tokens=False)
            accumulator, equation, answer = score_continuation(text, example, hidden)
            accumulators += accumulator
            equations += equation
            answers += complete and answer
    total = len(examples)
    metric = f"accumulator={accumulators}/{total}" if hidden else f"exact_match={answers}/{total}"
    print(f"{name} hidden={hidden} {metric} next_equation={equations}/{total}")


def score_continuation(text, example, hidden):
    trace, boundary, answer = text.partition("</think>")
    first, newline, _ = trace.lstrip().partition("\n")
    expected = str(example.steps[hidden]).split()
    words = first.split()
    accumulator = words[:1] == expected[:1]
    equation = bool(boundary or newline) and words == expected
    correct = bool(boundary) and answer.strip().removeprefix("Answer:").strip() == example.answer
    return accumulator, equation, correct

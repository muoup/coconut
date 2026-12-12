import torch

from data.arithmetic import DEPTH
from data.dataset import prompt_ids
from model.coconut import rollout
from model.inference import generate, prefix_embeddings


@torch.inference_mode()
def compare(model, tokenizer, examples, *, direct_only=False, max_new_tokens: int = 8):
    if not direct_only and len(examples) < 2:
        raise ValueError("Shuffling requires at least two evaluation prompts")
    model.eval()
    prompts = [
        torch.tensor(prompt_ids(tokenizer, example.prompt), device=model.device)
        for example in examples
    ]
    controls = {"direct": [None] * len(prompts)}
    if not direct_only:
        states = [torch.cat(rollout(model, [prompt], DEPTH)) for prompt in prompts]
        controls["continuous"] = states
        controls["zeroed"] = [torch.zeros_like(state) for state in states]
        controls["shuffled"] = states[1:] + states[:1]
    for name, histories in controls.items():
        correct = invalid = 0
        probabilities = []
        for prompt, history, example in zip(prompts, histories, examples):
            prefix = prefix_embeddings(model, tokenizer, prompt, history, force_answer=True)
            answer = tokenizer.encode(example.answer, add_special_tokens=False)
            expected = torch.tensor(answer + [tokenizer.eos_token_id], device=model.device)
            probabilities.append(answer_probability(model, prefix, expected))
            output = generate(model, prefix, max_new_tokens)
            text = tokenizer.decode(output[:-1], skip_special_tokens=False)
            if output[-1] != tokenizer.eos_token_id or not text.removeprefix("-").isdigit():
                invalid += 1
            elif text == example.answer:
                correct += 1
        probability = torch.stack(probabilities).mean().item()
        print(f"{name}: exact_match={correct}/{len(examples)} invalid={invalid} "
              f"mean_answer_probability={probability:.5g}")


def answer_probability(model, prefix, expected):
    suffix = model.get_input_embeddings()(expected[:-1])
    inputs = torch.cat((prefix, suffix))
    logits = model(inputs_embeds=inputs[None], logits_to_keep=len(expected), use_cache=False).logits[0]
    log_probs = logits.float().log_softmax(dim=-1)
    return log_probs.gather(1, expected[:, None]).sum().exp()

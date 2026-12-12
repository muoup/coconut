import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.dataset import answer_prefix


def load_model(source, device, adapter=None):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tokenizer


def prefix_embeddings(model, tokenizer, prompt, history=None, *, force_answer=False):
    embed = model.get_input_embeddings()
    parts = [embed(prompt)]
    if history is not None:
        parts.append(history)
    if force_answer:
        boundary = torch.tensor(answer_prefix(tokenizer), device=model.device)
        parts.append(embed(boundary))
    return torch.cat(parts)


def generate(model, prefix, max_new_tokens):
    return model.generate(
        inputs_embeds=prefix[None],
        attention_mask=torch.ones(1, len(prefix), device=model.device, dtype=torch.long),
        do_sample=False,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
    )[0]

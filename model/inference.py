import torch
from peft import PeftModel
from torch.nn.utils.rnn import pad_sequence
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


def padded_prefixes(prefixes):
    inputs = pad_sequence(prefixes, batch_first=True, padding_side="left")
    lengths = torch.tensor([len(p) for p in prefixes], device=inputs.device)
    mask = torch.arange(inputs.size(1), device=inputs.device) >= inputs.size(1) - lengths[:, None]
    return inputs, mask.long()


def generate(model, tokenizer, prefixes, max_new_tokens):
    inputs, mask = padded_prefixes(prefixes)
    outputs = model.generate(
        inputs_embeds=inputs,
        attention_mask=mask,
        do_sample=False,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
    ).tolist()
    eos = tokenizer.eos_token_id
    return [row[:row.index(eos) + 1] if eos in row else row for row in outputs]

import torch
from transformers import Lfm3Config, Lfm3ForCausalLM

from model.lfm3 import LFM3
from reasoning.layout import Encoder


torch.set_num_threads(1)


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return [1] + self.encode(messages[0]["content"]) + [3]

    def encode(self, text, **kwargs):
        return list(map(ord, text.replace("</think>", chr(4))))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens)).replace(chr(4), "</think>")


def tiny(sliding_window=5):
    torch.manual_seed(42)
    config = Lfm3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=3, head_dim=16,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=256,
        layer_types=["conv", "full_attention", "sliding_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2, sliding_window=sliding_window,
    )
    return LFM3.trainable(Lfm3ForCausalLM(config), 4), Encoder(Tokenizer())

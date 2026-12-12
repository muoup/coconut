import re
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import Lfm3Config, Lfm3ForCausalLM

from data.arithmetic import DEPTH, RANGES, Example, split
from data.dataset import LATENT, collate, encode
from model.coconut import training_loss
from model.controls import answer_probability


class CharacterTokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        return list(map(ord, messages[0]["content"] + "<think>"))

    def encode(self, text, **kwargs):
        return list(map(ord, text))


class CoconutTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.examples = [
            Example("A", ("a", "b", "c", "d"), "-42"),
            Example("Longer", ("e", "f", "g", "h"), "19"),
        ]

    def test_difficulty_keeps_operation_count_fixed(self):
        for difficulty, (low, high) in RANGES.items():
            training, held_out = split(42, 32, 16, difficulty)
            for example in training + held_out:
                self.assertEqual(len(example.steps), DEPTH)
                operands = list(map(int, re.findall(r"\d+", example.prompt)))
                self.assertEqual(len(operands), DEPTH + 1)
                self.assertTrue(all(low <= n <= high for n in operands))
                self.assertEqual(example.steps[-1].split()[-1], example.answer)

    def test_curriculum_replaces_whole_steps_and_masks_forced_prefix(self):
        for stage in range(DEPTH + 1):
            rows = [encode(self.tokenizer, e, stage) for e in self.examples]
            batch = collate(rows, 0)
            for i, example in enumerate(self.examples):
                rest = "\n".join(example.steps[stage:])
                prefix = list(map(ord, example.prompt + "<think>")) + [LATENT] * stage
                suffix = rest + "</think>Answer: " + example.answer
                self.assertEqual(rows[i][0].tolist(), prefix + list(map(ord, suffix)) + [2])
                expected = suffix if rest else example.answer
                targets = batch["labels"][i]
                self.assertEqual(targets[targets != -100].tolist(), list(map(ord, expected)) + [2])
                self.assertTrue(batch["attention_mask"][i, :len(prefix)].all())

    def test_batched_feedback_and_final_answer_loss(self):
        torch.manual_seed(42)
        config = Lfm3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=3, head_dim=16,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=256,
            layer_types=["conv", "full_attention", "sliding_attention"],
            pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        adapter = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=4)
        model = get_peft_model(Lfm3ForCausalLM(config), adapter)
        rows = [encode(self.tokenizer, e, DEPTH) for e in self.examples]
        batch = collate(rows, 0)
        targets = batch["labels"].ne(-100).sum().item()
        loss, thoughts = training_loss(model, batch, targets, DEPTH, diagnose=True)
        loss.backward()
        for h in thoughts:
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertGreater(h.grad.norm().item(), 0)
        self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in model.parameters()))
        with torch.no_grad():
            log_probability = 0
            embed = model.get_input_embeddings()
            for i, (tokens, start) in enumerate(rows):
                offset = tokens.tolist().index(LATENT)
                prefix = embed(tokens[:offset])
                for h in thoughts:
                    state = model.get_base_model().model(
                        inputs_embeds=prefix[None], use_cache=False
                    ).last_hidden_state[0, -1]
                    torch.testing.assert_close(h[i], state, atol=2e-5, rtol=2e-5)
                    prefix = torch.cat((prefix, state[None]))
                prefix = torch.cat((prefix, embed(tokens[offset + DEPTH:start])))
                log_probability += answer_probability(model, prefix, tokens[start:]).log()
            torch.testing.assert_close(loss, -log_probability / targets)

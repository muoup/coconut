import unittest
from copy import deepcopy

import torch
from peft import LoraConfig, get_peft_model
from transformers import Lfm3Config, Lfm3ForCausalLM

from data.arithmetic import split
from data.dataset import collate
from training.trainer import train


class TrainingTests(unittest.TestCase):
    def test_holdout_is_stable_as_training_grows(self):
        small, held_out = split(42, 8, 16)
        large, repeated = split(42, 256, 16)
        self.assertEqual(held_out, repeated)
        self.assertEqual(small, large[:8])
        self.assertEqual(len({e.prompt for e in large + held_out}), 272)

    def test_labels_exclude_prompt_and_padding(self):
        batch = collate([(torch.tensor([1, 2, 3, 4]), torch.tensor([-100, -100, 3, 4])),
                         (torch.tensor([5, 6]), torch.tensor([-100, 6]))], 0)
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 3, 4], [-100, 6, -100, -100]])

    def test_accumulation_weights_each_target_token_equally(self):
        torch.manual_seed(42)
        config = Lfm3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["conv", "full_attention", "sliding_attention"],
            vocab_size=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        adapter = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=4)
        model = get_peft_model(Lfm3ForCausalLM(config), adapter)
        accumulated = deepcopy(model)
        rows = []
        for n in (8, 15, 9, 12):
            tokens = torch.randint(3, 256, (n,))
            labels = tokens.clone()
            labels[:3] = -100
            rows.append((tokens, labels))
        train(model, [collate(rows, 0)], 1, 1e-4)
        train(accumulated, [collate(rows[:2], 0), collate(rows[2:], 0)], 2, 1e-4)
        for full, partial in zip(model.parameters(), accumulated.parameters(), strict=True):
            if full.requires_grad:
                self.assertIsNotNone(full.grad)
                torch.testing.assert_close(full.grad, partial.grad, atol=2e-6, rtol=1e-4)

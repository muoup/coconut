import re
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import Lfm3Config, Lfm3ForCausalLM

from data.arithmetic import DEPTH, RANGES, Example, split
from data.dataset import LATENT, collate, encode, weighted_batch
from model.coconut import training_loss
from model.controls import answer_probabilities, score_continuation
from model.inference import generate


class CharacterTokenizer:
    eos_token_id = 2
    pad_token_id = 0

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
                self.assertEqual(str(example.steps[-1].result), example.answer)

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

    def tiny_model(self, sliding_window=256):
        torch.manual_seed(42)
        config = Lfm3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=3, head_dim=16,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=256,
            layer_types=["conv", "full_attention", "sliding_attention"],
            pad_token_id=0, bos_token_id=1, eos_token_id=2, sliding_window=sliding_window,
        )
        adapter = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=4)
        return get_peft_model(Lfm3ForCausalLM(config), adapter)

    def test_cached_loss_and_gradients_match_full_prefix(self):
        model = self.tiny_model(sliding_window=5)
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            torch.nn.init.normal_(p, std=0.025)
        rows = [encode(self.tokenizer, e, hidden, latents_per_step=4)
                for e, hidden in zip(self.examples, [(0, 1), (1, 3)])]
        examples, _ = split(42, 2, 0, "easy")
        cases = [
            (collate(rows, 0), 8),
            (weighted_batch(self.tokenizer, examples, (0, 2), 4, 0.7), 8),
            (weighted_batch(self.tokenizer, examples, (0, 1, 2, 3), 4, 0.7), 16),
        ]
        for batch, count in cases:
            with self.subTest(count=count, weighted="loss_weights" in batch):
                model.zero_grad(set_to_none=True)
                loss, thoughts = training_loss(model, batch, 2, count, diagnose=True, per_example=True)
                loss.backward()
                gradients = [p.grad for p in params]
                model.zero_grad(set_to_none=True)
                cached, states = training_loss(model, batch, 2, count, diagnose=True,
                                               per_example=True, training_cache=True)
                cached.backward()
                torch.testing.assert_close(cached, loss)
                for h, state in zip(thoughts, states, strict=True):
                    torch.testing.assert_close(state, h, atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(state.grad, h.grad, atol=2e-6, rtol=1e-4)
                for p, grad in zip(params, gradients):
                    torch.testing.assert_close(p.grad, grad, atol=2e-6, rtol=1e-4)

    def test_cached_forward_only_visits_new_positions(self):
        model = self.tiny_model()
        widths = []

        def record(module, args, kwargs):
            widths.append(kwargs["inputs_embeds"].size(1))

        row = encode(self.tokenizer, self.examples[0], (0, 2), latents_per_step=4)
        with model.get_base_model().model.register_forward_pre_hook(record, with_kwargs=True):
            training_loss(model, collate([row], 0), 1, 8, training_cache=True)
        self.assertEqual(sum(widths), len(row[0]))
        self.assertEqual(widths[1:-1], [1, 1, 1, 3, 1, 1, 1])

    def test_batched_feedback_and_final_answer_loss(self):
        model = self.tiny_model()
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
            for i, (tokens, labels) in enumerate(rows):
                start = labels.ne(-100).nonzero()[0].item()
                offset = tokens.tolist().index(LATENT)
                prefix = embed(tokens[:offset])
                for h in thoughts:
                    state = model.get_base_model().model(
                        inputs_embeds=prefix[None], use_cache=False
                    ).last_hidden_state[0, -1]
                    torch.testing.assert_close(h[i], state, atol=2e-5, rtol=2e-5)
                    prefix = torch.cat((prefix, state[None]))
                prefix = torch.cat((prefix, embed(tokens[offset + DEPTH:start])))
                log_probability += answer_probabilities(model, [prefix], [tokens[start:]])[0].log()
            torch.testing.assert_close(loss, -log_probability / targets)

    def test_compression_changes_slots_independently_of_hidden_equations(self):
        for count in (1, 2, 4):
            tokens, labels = encode(self.tokenizer, self.examples[0], 2, latents_per_step=count)
            self.assertEqual(tokens.eq(LATENT).sum().item(), 2 * count)
            self.assertEqual(labels[labels != -100][:-1].tolist(), list(map(ord, "c\nd</think>Answer: -42")))

    def test_weighted_targets_match_average_of_individual_losses(self):
        model = self.tiny_model()
        rows = [encode(self.tokenizer, self.examples[0], 0), encode(self.tokenizer, self.examples[1], 4)]
        losses = []
        for row, count in zip(rows, (0, 4)):
            batch = collate([row], 0)
            weighted, _ = training_loss(model, batch, 2, count, per_example=True)
            unweighted, _ = training_loss(model, batch, row[1].ne(-100).sum().item(), count)
            losses.append((weighted, unweighted))
        torch.testing.assert_close(sum(w for w, _ in losses), sum(u for _, u in losses) / 2)

    def test_sparse_projection_matches_full_lm_loss_and_gradients(self):
        model = self.tiny_model()
        rows = [encode(self.tokenizer, e, 0) for e in self.examples]
        batch = collate(rows, 0)
        count = batch["labels"].ne(-100).sum().item()
        original = model(**batch, use_cache=False).loss
        original.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        gradients = [p.grad.clone() for p in params]
        model.zero_grad(set_to_none=True)
        loss, _ = training_loss(model, batch, count, 0)
        loss.backward()
        torch.testing.assert_close(original, loss)
        for param, grad in zip(params, gradients):
            torch.testing.assert_close(param.grad, grad, atol=2e-6, rtol=1e-4)

    @torch.inference_mode()
    def test_batched_evaluation_matches_single_examples(self):
        model = self.tiny_model().eval()
        prefixes = [torch.randn(n, 32) for n in (7, 12)]
        expected = [torch.tensor([4, 2]), torch.tensor([6, 7, 8, 2])]
        probabilities = answer_probabilities(model, prefixes, expected)
        outputs = generate(model, self.tokenizer, prefixes, 6)
        for i, prefix in enumerate(prefixes):
            single = answer_probabilities(model, [prefix], [expected[i]])[0]
            torch.testing.assert_close(probabilities[i].log(), single.log())
            self.assertEqual(outputs[i], generate(model, self.tokenizer, [prefix], 6)[0])

    def test_recovery_distinguishes_accumulator_equation_and_answer(self):
        example = Example("A", ("2 - 7 = -5", "-5 * 2 = -10", "-10 + 6 = -4"), "-4")
        cases = [
            ("-5 * 2 = -10\n-10 + 6 = -4</think>Answer: -4", (True, True, True)),
            ("-5 * 2 = -12\n", (True, False, False)),
            ("-50 * 2 = -100\n", (False, False, False)),
            ("-5 * 2 = -10", (True, False, False)),
            ("</think>Answer: -4", (False, False, True)),
        ]
        for text, expected in cases:
            self.assertEqual(score_continuation(text, example, 1), expected)

    def test_interleaved_labels_and_forced_suffix(self):
        cases = [
            ((0, 2), "b\nd</think>Answer: -42"),
            ((1, 3), "a\nc\n-42"),
            ((2, 3), "a\nb\n-42"),
        ]
        for hidden, expected in cases:
            tokens, labels = encode(self.tokenizer, self.examples[0], hidden, latents_per_step=2)
            self.assertEqual(tokens.eq(LATENT).sum().item(), 4)
            self.assertTrue(labels[tokens == LATENT].eq(-100).all())
            self.assertEqual(labels[labels != -100].tolist(), list(map(ord, expected)) + [2])

    def test_interleaved_feedback_matches_incremental_forward(self):
        model = self.tiny_model()
        rows = [encode(self.tokenizer, e, hidden, latents_per_step=2)
                for e, hidden in zip(self.examples, [(0, 2), (1, 3)])]
        batch = collate(rows, 0)
        targets = batch["labels"].ne(-100).sum().item()
        loss, thoughts = training_loss(model, batch, targets, 4, diagnose=True)
        loss.backward()
        for h in thoughts:
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertTrue(h.grad.norm(dim=-1).gt(0).all())

        with torch.no_grad():
            reference = 0
            for i, (tokens, labels) in enumerate(rows):
                parts = []
                j = 0
                for token in tokens:
                    if token == LATENT:
                        prefix = torch.stack(parts)[None]
                        state = model.get_base_model().model(inputs_embeds=prefix, use_cache=False).last_hidden_state[0, -1]
                        torch.testing.assert_close(thoughts[j][i], state, atol=2e-5, rtol=2e-5)
                        j += 1
                        parts.append(state)
                    else:
                        parts.append(model.get_input_embeddings()(token))
                output = model(inputs_embeds=torch.stack(parts)[None], labels=labels[None], use_cache=False)
                reference += output.loss * labels.ne(-100).sum()
            torch.testing.assert_close(loss, reference / targets)

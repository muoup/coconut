import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from infer import checkpoint, format_response
from model.inference import prefix_embeddings


class InferenceTests(unittest.TestCase):
    def test_display_separates_latents_from_decoded_tokens(self):
        header, body = format_response("3 + 4 = 7</think>Answer: 7", 2, 12, True).split("\n\n", 1)
        self.assertEqual(header.count("◆"), 2)
        self.assertIn("12 generated tokens", header)
        self.assertIn("EOS", header)
        self.assertEqual(body, "3 + 4 = 7\n\nAnswer: 7")

    def test_display_shows_direct_and_truncated_generation(self):
        display = format_response("42", 0, 1, False)
        self.assertNotIn("◆", display)
        self.assertIn("0 latent", display)
        self.assertIn("1 generated token  ·  token limit", display)
        self.assertTrue(display.endswith("42"))

    def test_checkpoint_uses_parent_metadata_only_for_intermediate_stages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "stage-2"
            stage.mkdir()
            for folder in (root, stage):
                (folder / "adapter_config.json").write_text('{"base_model_name_or_path":"base"}')
            self.assertEqual(checkpoint(root), ("base", 0, False, 8))
            run = {"coconut": True, "model": "local", "max_new_tokens": 12}
            (root / "run.json").write_text(json.dumps(run))
            self.assertEqual(checkpoint(root), ("local", 4, True, 12))
            self.assertEqual(checkpoint(stage), ("local", 2, False, 12))

    def test_continuous_adapter_uses_one_position_per_operation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adapter_config.json").write_text("{}")
            run = {"coconut": True, "model": "local", "curriculum": "continuous", "max_latents": 8}
            (root / "run.json").write_text(json.dumps(run))
            self.assertEqual(checkpoint(root, "Evaluate (17 - 3) * 5."), ("local", 2, True, 8))
            self.assertEqual(checkpoint(root, "Evaluate 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10."),
                             ("local", 8, True, 8))
            self.assertEqual(checkpoint(root, "Unstructured prompt"), ("local", 4, True, 8))

    def test_latent_history_and_answer_boundary_are_independent(self):
        class Model:
            device = "cpu"

            def get_input_embeddings(self):
                return lambda ids: ids.float()[:, None]

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                return list(map(ord, text))

        model = Model()
        tokenizer = Tokenizer()
        prompt = torch.tensor([1, 2])
        boundary = torch.tensor(list(map(ord, "</think>Answer: ")))
        for history in (None, torch.tensor([[3.5], [4.5]])):
            for force in (False, True):
                prefix = prefix_embeddings(model, tokenizer, prompt, history, force_answer=force)
                expected = prompt.float()
                if history is not None:
                    expected = torch.cat((expected, history.flatten()))
                if force:
                    expected = torch.cat((expected, boundary))
                torch.testing.assert_close(prefix.flatten(), expected)

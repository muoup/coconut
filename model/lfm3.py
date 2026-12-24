import json
from dataclasses import asdict

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from reasoning.feedback import Feedback
from reasoning.layout import Encoder, Layout


def load_base(source, device, revision=None):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, revision=revision, attn_implementation="sdpa")
    if base.config.model_type != "lfm3":
        raise ValueError("Expected LFM3")
    revision = getattr(base.config, "_commit_hash", None) or revision
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    return base.to(device), Encoder(tokenizer), revision


def load_feedback(path, settings, model, *, rms_features=None):
    learned = settings.get("learned", False)
    halting = settings.get("halting", False)
    size = model.embed.weight.size(1) if (learned or halting) else None
    saved_rms = settings.get("rms_features", False)
    if rms_features is None:
        rms_features = saved_rms
    feedback = Feedback(settings["scale"], size, max_gate=settings.get("max_gate", 0.4),
                        gate=learned, halting=halting, rms_features=rms_features)
    if size:
        weights = load_file(path / "feedback.safetensors")
        if rms_features != saved_rms:
            ratio = size ** (-0.5 if rms_features else 0.5)
            for name in ("gate.weight", "stopper.weight"):
                if name in weights:
                    weights[name] = weights[name] * ratio
        feedback.load_state_dict(weights)
    return feedback.to(model.device)


class LFM3:
    def __init__(self, adapter, feedback=None):
        self.adapter = adapter
        self.feedback = feedback or Feedback()
        base = adapter.get_base_model()
        self.backbone = base.model
        self.embed = base.get_input_embeddings()
        self.project = base.lm_head
        self.device = self.embed.weight.device

    @classmethod
    def trainable(cls, base, rank, initialize=None, *, lora_dropout=0.0):
        if initialize:
            config = LoraConfig.from_pretrained(initialize)
            if config.r != rank or config.lora_alpha != 2 * rank:
                raise ValueError("Initialization requires matching adapter rank and scale")
            return cls(PeftModel.from_pretrained(base, initialize, is_trainable=True))
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank,
                            lora_dropout=lora_dropout, target_modules="all-linear")
        return cls(get_peft_model(base, config))

    def export(self, path, layout, source, revision, *, answer_prefix="", **metadata):
        self.adapter.save_pretrained(path, save_embedding_layers=False)
        settings = dict(source=source, revision=revision, layout=asdict(layout),
                        scale=self.feedback.scale, answer_prefix=answer_prefix, **metadata)
        if self.feedback.gate is not None:
            settings["learned"] = True
            settings["max_gate"] = self.feedback.max_gate
        if self.feedback.stopper is not None:
            settings["halting"] = True
        if self.feedback.gate is not None or self.feedback.stopper is not None:
            settings["rms_features"] = self.feedback.rms_features
            save_file(self.feedback.state_dict(), path / "feedback.safetensors")
        (path / "reasoning.json").write_text(json.dumps(settings, indent=2) + "\n")


def load_export(path, device):
    settings = json.loads((path / "reasoning.json").read_text())
    base, encoder, _ = load_base(settings["source"], device, settings["revision"])
    encoder.answer_prefix = settings.get("answer_prefix", " ")
    adapter = PeftModel.from_pretrained(base, path).eval()
    model = LFM3(adapter)
    model.feedback = load_feedback(path, settings, model)
    return model, encoder, Layout(**settings["layout"]), settings

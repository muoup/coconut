import json
import platform
import subprocess
from dataclasses import asdict

import peft
import torch
import transformers

from experiment.bundle import bundle
from tasks.task import Example, splits


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def environment(model):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return dict(commit=commit.stdout.strip(), python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, peft=peft.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name() if model.device.type == "cuda" else "cpu",
                dtype=str(model.embed.weight.dtype), attention=model.backbone.config._attn_implementation)


def prepare(root, suite, config, encoder=None):
    root.mkdir(parents=True, exist_ok=True)
    data = splits(suite.task, suite.seed, encoder=encoder, limit=suite.limit,
                  validation=suite.validation_size, test=suite.test_size, train=suite.train_size)
    for name, rows in data.items():
        path = root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    bundle(root / "source.zip")
    write_json(root / "config.json", dict(**config, suite=asdict(suite)))


def read_split(root, name):
    with (root / f"{name}.jsonl").open() as stream:
        return [Example.load(json.loads(line)) for line in stream]


class Recorder:
    def __init__(self, root):
        self.paths = {key: root / f"{key}.jsonl" for key in ("metrics", "predictions")}

    def offsets(self):
        return {key: path.stat().st_size if path.exists() else 0 for key, path in self.paths.items()}

    def restore(self, offsets):
        for key, path in self.paths.items():
            size = offsets.get(key, 0)
            if size and (not path.exists() or path.stat().st_size < size):
                raise ValueError(f"Incomplete log {path}")
            if path.exists() and path.stat().st_size > size:
                temp = path.with_suffix(".tmp")
                with path.open("rb") as stream:
                    temp.write_bytes(stream.read(size))
                temp.replace(path)

    def record(self, event, metrics, rows=()):
        with self.paths["metrics"].open("a") as stream:
            print(json.dumps({**event, **metrics}), file=stream)
        if rows:
            with self.paths["predictions"].open("a") as stream:
                for row in rows:
                    print(json.dumps({**event, **row}), file=stream)
        if event["split"] != "train" or event["update"] == 1 or event["update"] % 10 == 0:
            keys = ("loss", "answer_ce", "written_ce", "hidden_fraction", "teacher_ce", "kl_loss", "alignment_loss", "stop_loss", "lr",
                    "gate_mean", "gate_std", "gate_grad_norm", "stop_grad_norm",
                    "stop_final", "stop_early", "peak_latent_grad", "seconds",
                    "accuracy", "answer_nll", "teacher_nll", "truncated",
                    "first_step_ce", "conditional_answer_nll", "shuffle_first_step_increase",
                    "mean_latent_slots", "target_slots", "slot_mae", "at_cap", "target_clipped",
                    "shuffle_coverage", "shuffle_nll_increase", "shuffle_accuracy_drop", "cross_example_cosine_mean",
                    "openthink_accuracy", "musique_accuracy", "traversal_accuracy",
                    "openthink_answer_nll", "musique_answer_nll", "traversal_answer_nll",
                    "recovery", "counterfactual_match", "median_latency_ms")
            values = " ".join(f"{k}={metrics[k]:.4g}" for k in keys if k in metrics)
            print(*event.values(), values, flush=True)

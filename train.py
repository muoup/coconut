import argparse
import json
import math
import signal
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from experiment.config import experiment
from experiment.metrics import prepare
from experiment.runner import run_suite
from model.lfm3 import load_base


def select(suite, arms, initialize):
    names = {arm.name for arm in suite.arms}
    selected = set(arms or names)
    if not selected <= names:
        raise ValueError(f"Unknown arms {selected - names}")
    if initialize and len(selected) != 1:
        raise ValueError("Select a single arm when initializing from an export")
    if not initialize:
        for arm in reversed(suite.arms):
            if arm.name in selected and arm.parent:
                selected.add(arm.parent)
    return [arm.name for arm in suite.arms if arm.name in selected]


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--resume", type=Path)
    parser.add_argument("--experiment")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--minutes", type=float)
    args = parser.parse_args()
    if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("Use a positive time budget")
    interrupted = False

    def request_pause(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, request_pause)
    root = args.resume or args.output
    if args.resume:
        if any((args.experiment, args.arms, args.initialize, args.model, args.revision)):
            parser.error("Resume uses the saved experiment and model settings")
        config = json.loads((root / "config.json").read_text())
        suite = experiment(config["experiment"])
        saved = config["suite"]
        saved.setdefault("preview_controls", [])
        saved.setdefault("max_minutes", None)
        saved.setdefault("validation_controls", [])
        saved.setdefault("lora_dropout", 0.0)
        saved.setdefault("warmup", 0)
        if config["experiment"] == "musique":
            saved["task"].setdefault("distractors", 0)
            saved["task"].setdefault("full_trace", False)
        if config["experiment"] == "mixed":
            for name in ("openthink", "musique"):
                saved["task"]["sources"][name][0].setdefault("full_trace", False)
        for arm in saved["arms"]:
            arm.setdefault("gate_lr", None)
            arm.setdefault("max_gate", 0.4)
            arm.setdefault("latent_grad_clip", None)
            arm.setdefault("alignment_weight", 0.0)
            arm.setdefault("kl_weight", 0.0)
            arm.setdefault("teacher_ce_weight", 0.0)
            arm.setdefault("stop_lr", None)
            arm.setdefault("rms_features", False)
            arm.setdefault("kl_temperature", 2.0)
            arm.setdefault("stop_weight", 0.0)
            for stage in arm["stages"]:
                stage.setdefault("max_target_slots", None)
                stage.setdefault("prefix", None)
                layout = stage["layout"]
                layout.setdefault("compression", 0)
                layout.setdefault("min_slots", 1)
                layout.setdefault("max_slots", 64)
        if saved != json.loads(json.dumps(asdict(suite))):
            parser.error("Experiment definition differs from the saved config")
    else:
        if root.exists():
            parser.error("Choose a fresh output directory or use --resume")
        name = args.experiment or "traversal"
        suite = experiment(name)
        source = args.model or "LiquidAI/LFM3-1.7B"
        if Path(source).is_dir():
            source = str(Path(source).resolve())
        revision = args.revision
        if args.initialize:
            settings = json.loads((args.initialize / "reasoning.json").read_text())
            if not args.model:
                source = settings["source"]
            revision = args.revision or settings["revision"]
            if (source, revision) != (settings["source"], settings["revision"]):
                parser.error("Branch from the same base model and revision")
        config = dict(experiment=name, source=source, revision=revision,
                      arms=select(suite, args.arms, args.initialize),
                      initialize=str(args.initialize.resolve()) if args.initialize else None)
    base, encoder, revision = load_base(config["source"], args.device, config["revision"])
    if args.resume:
        encoder.answer_prefix = config.get("answer_prefix", " ")
    else:
        config["answer_prefix"] = encoder.answer_prefix
        config["revision"] = revision
        prepare(root, suite, config, encoder)
    deadline = math.inf
    if args.minutes and (not suite.max_minutes or args.minutes < suite.max_minutes):
        deadline = perf_counter() + args.minutes * 60
    status = run_suite(root, config, suite, base, encoder, deadline, pause=lambda: interrupted)
    print(f"Suite {status} at {root}")


if __name__ == "__main__":
    main()

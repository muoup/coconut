import argparse
import json
from pathlib import Path

from evaluation.benchmark import benchmark
from evaluation.evaluate import evaluate
from experiment.config import experiment
from experiment.metrics import Recorder, read_split
from model.lfm3 import load_export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--split", choices=["validation", "test", "train"], default="validation")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.adapter.parent.parent
    config = json.loads((root / "config.json").read_text())
    suite = experiment(config["experiment"])
    examples = read_split(root, args.split)
    model, encoder, layout, settings = load_export(args.adapter, args.device)
    event = {key: settings[key] for key in ("arm", "stage", "update")}
    event["split"] = args.split
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        recorder = Recorder(args.output)
    results = evaluate(model, encoder, suite.task, examples, layout, settings["limit"],
                       suite.eval_batch_size, controls=args.controls, prefixes=args.controls)
    for condition, metrics, rows in results:
        if args.output:
            recorder.record(dict(**event, condition=condition), metrics, rows)
        print(json.dumps(dict(condition=condition, **metrics)))
    if args.benchmark > 0:
        prompts = [e.prompt for e in examples[:args.benchmark]]
        metrics = benchmark(model, encoder, prompts, layout, settings["limit"])
        if args.output:
            recorder.record(dict(**event, condition="benchmark"), metrics)
        print(json.dumps(metrics))


if __name__ == "__main__":
    main()

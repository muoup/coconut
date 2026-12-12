import argparse
import json
import re
from pathlib import Path

import torch

from data.arithmetic import RANGES, split
from data.dataset import prompt_ids
from model.controls import compare
from model.inference import generate, load_model, prefix_embeddings


@torch.inference_mode()
def evaluate(model, tokenizer, examples, max_new_tokens: int, *, explicit=False):
    model.eval()
    correct = 0
    truncated = 0
    malformed = 0
    for example in examples:
        ids = prompt_ids(tokenizer, example.prompt)
        prompt = torch.tensor(ids, device=model.device)
        prefix = prefix_embeddings(model, tokenizer, prompt)
        output = generate(model, tokenizer, [prefix], max_new_tokens)[0]
        if output[-1] != tokenizer.eos_token_id:
            truncated += 1
            continue
        text = tokenizer.decode(output[:-1], skip_special_tokens=False)
        _, boundary, answer = text.partition("</think>")
        if explicit:
            answer = answer.strip().removeprefix("Answer:").strip()
        if not boundary or not re.fullmatch(r"-?\d+", answer.strip()):
            malformed += 1
        elif answer.strip() == example.answer:
            correct += 1
    print(f"exact_match={correct}/{len(examples)} truncated={truncated} malformed={malformed}")
    return correct / len(examples)


def held_out_examples(adapter, run, seed, size, level):
    excluded = set()
    if run.get("curriculum") in ("continuous", "gated"):
        root = adapter.parent if run.get("curriculum") == "gated" and adapter.name.startswith("step-") else adapter
        with (root / "schedule.jsonl").open() as stream:
            for line in stream:
                excluded.update(json.loads(line)["prompts"])
        if run.get("curriculum") == "gated":
            with (root / "gates.jsonl").open() as stream:
                for line in stream:
                    excluded.update(row["prompt"] for row in json.loads(line)["predictions"])
    elif run and level == run["difficulty"]:
        count = run["steps"] * run["batch_size"] * run["accumulation"]
        training, _ = split(run["seed"], count, run["eval_size"], level)
        excluded = {example.prompt for example in training}
    _, candidates = split(seed, 0, size + len(excluded), level)
    return [e for e in candidates if e.prompt not in excluded][:size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--difficulty", choices=RANGES)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    run = {}
    if args.adapter:
        run = json.loads((args.adapter / "run.json").read_text())
        if not run.get("coconut"):
            parser.error("Expected a Coconut run directory")
    size = args.eval_size if args.eval_size is not None else run.get("eval_size", 16)
    seed = args.seed if args.seed is not None else run.get("seed", 42)
    limit = args.max_new_tokens if args.max_new_tokens is not None else run.get("max_new_tokens", 256)
    if size < 1 or limit < 1 or (args.adapter and size < 2):
        parser.error("Use positive limits and at least two examples for shuffled evaluation")
    source = args.model or run.get("model", "LiquidAI/LFM3-1.7B")
    model, tokenizer = load_model(source, args.device, args.adapter)
    difficulty = args.difficulty or run.get("difficulty")
    for level in ([difficulty] if difficulty else RANGES):
        print(f"difficulty={level}")
        examples = held_out_examples(args.adapter, run, seed, size, level)
        compare(model, tokenizer, examples, direct_only=not args.adapter,
                max_new_tokens=limit if args.adapter else 8,
                batch_size=16 if args.device == "cuda" else run.get("batch_size", 1),
                recovery=run.get("curriculum") == "continuous",
                max_digits=run.get("max_digits") if run.get("curriculum") in ("continuous", "gated") else None,
                latents_per_step=run.get("latents_per_step", 1))
        if not args.adapter:
            print("explicit", end=" ")
            evaluate(model, tokenizer, examples, limit, explicit=True)


if __name__ == "__main__":
    main()

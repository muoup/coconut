import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.arithmetic import RANGES, split
from data.dataset import prompt_ids
from evaluate import evaluate
from model.controls import compare
from training.curriculum import fit


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coconut", action="store_true", help="Replace four arithmetic steps one at a time")
    parser.add_argument("--difficulty", choices=RANGES)
    parser.add_argument("--epochs-per-stage", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="Optimizer updates per epoch per stage")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    if args.difficulty and not args.coconut:
        parser.error("--difficulty requires --coconut")
    if args.coconut:
        args.difficulty = args.difficulty or "medium"
        defaults = dict(steps=8, batch_size=1, accumulation=4, eval_size=16, max_new_tokens=8)
    else:
        defaults = dict(steps=2, batch_size=2, accumulation=1, eval_size=2, max_new_tokens=128)
    args.output = args.output or Path("checkpoints/coconut" if args.coconut else "checkpoints/arithmetic")
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.coconut and args.eval_size < 2:
        parser.error("Shuffled evaluation needs at least two examples")
    if args.epochs_per_stage <= 0 or not args.learning_rate > 0:
        parser.error("Training and evaluation settings must be positive")
    if args.output.exists():
        parser.error(f"Choose a new adapter directory, {args.output} already exists")
    return args


@torch.inference_mode()
def probe(model, tokens):
    model.eval()
    return model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits


def main():
    args = arguments()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    size = args.steps * args.batch_size * args.accumulation
    training, held_out = split(args.seed, size, args.eval_size, args.difficulty)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    prompt = torch.tensor([prompt_ids(tokenizer, held_out[0].prompt)], device=args.device)
    before = probe(model, prompt)
    args.output.mkdir(parents=True)
    (args.output / "run.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    fit(model, tokenizer, training, args)
    after = probe(model, prompt)
    if torch.equal(before, after):
        raise RuntimeError("Training did not change the probe logits")
    model.save_pretrained(args.output)
    base = model.unload()
    reloaded = PeftModel.from_pretrained(base, args.output)
    torch.testing.assert_close(probe(reloaded, prompt), after)
    print(f"Verified reloaded adapter at {args.output}")
    if args.coconut:
        compare(reloaded, tokenizer, held_out, max_new_tokens=args.max_new_tokens)
    else:
        evaluate(reloaded, tokenizer, held_out, args.max_new_tokens)


if __name__ == "__main__":
    main()

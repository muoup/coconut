import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.arithmetic import DEPTH, RANGES, split
from data.dataset import prompt_ids
from evaluate import evaluate
from model.controls import compare
from training.curriculum import fit


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coconut", action="store_true", help="Train with continuous thought positions")
    parser.add_argument("--training-cache", action="store_true",
                        help="Reuse differentiable LFM3 attention and convolution states across latent positions")
    parser.add_argument("--curriculum", choices=["fixed", "continuous", "gated"], default="fixed")
    parser.add_argument("--placement", choices=["mixed", "prefix"], default="mixed")
    parser.add_argument("--gate-interval", type=int, default=50)
    parser.add_argument("--gate-size", type=int, default=10)
    parser.add_argument("--gate-pass", type=int, default=9)
    parser.add_argument("--accumulator-weight", type=float, default=0.7)
    parser.add_argument("--max-digits", type=int)
    parser.add_argument("--difficulty-start", type=float)
    parser.add_argument("--difficulty-end", type=float)
    parser.add_argument("--difficulty-epsilon", type=float)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--max-latents", type=int)
    parser.add_argument("--explicit-fraction", type=float, default=0.15)
    parser.add_argument("--replay-fraction", type=float, default=0.15)
    parser.add_argument("--difficulty", choices=RANGES, help="Benchmark difficulty, also training difficulty for fixed stages")
    parser.add_argument("--epochs-per-stage", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="Total updates, or updates per fixed-stage epoch")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    if args.difficulty and not args.coconut:
        parser.error("--difficulty requires --coconut")
    gated = args.curriculum == "gated"
    settings = dict(max_digits=4 if gated else 3, max_depth=4 if gated else 6,
                    difficulty_start=2 if gated else 1.0, difficulty_end=6 if gated else 8.0,
                    difficulty_epsilon=0.5 if gated else 1.5)
    for key, value in settings.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.latents_per_step = 4 if gated else 1
    if args.max_latents is None:
        args.max_latents = args.max_depth * args.latents_per_step if gated else 8
    if args.curriculum != "fixed":
        if not args.coconut or args.epochs_per_stage != 1:
            parser.error("This curriculum requires --coconut and uses --steps without repeated epochs")
        if args.max_digits < 1:
            parser.error("Maximum digits must be positive")
        if not all(map(math.isfinite, (args.difficulty_start, args.difficulty_end, args.difficulty_epsilon))):
            parser.error("Difficulty settings must be finite")
        if args.difficulty_start > args.difficulty_end or args.difficulty_epsilon < 0:
            parser.error("Difficulty must be nondecreasing with nonnegative epsilon")
        if args.max_depth < DEPTH or args.max_latents < args.max_depth * args.latents_per_step:
            parser.error("Use max-depth >= 4 and enough latent slots for every operation")
        if not (0 <= args.explicit_fraction and 0 <= args.replay_fraction
                and args.explicit_fraction + args.replay_fraction < 1):
            parser.error("Explicit and replay fractions must be nonnegative and sum to less than one")
        args.difficulty = args.difficulty or "medium"
        if gated:
            if args.gate_interval < 1 or not 1 <= args.gate_pass <= args.gate_size:
                parser.error("Use a positive gate interval and 1 <= gate-pass <= gate-size")
            if not 0 <= args.accumulator_weight <= 1:
                parser.error("Accumulator weight must be between zero and one")
            if not all(float(d).is_integer() for d in (args.difficulty_start, args.difficulty_end)):
                parser.error("Gated difficulty levels must be integers")
            args.difficulty_start = int(args.difficulty_start)
            args.difficulty_end = int(args.difficulty_end)
            if not 1 <= args.difficulty_start <= args.difficulty_end <= args.max_depth + 2:
                parser.error("Choose levels between 1 and max-depth + 2")
            defaults = dict(steps=1600, batch_size=2, accumulation=4, eval_size=128, max_new_tokens=12)
        else:
            defaults = dict(steps=800, batch_size=4, accumulation=2, eval_size=128, max_new_tokens=12)
    elif args.coconut:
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
    if args.curriculum != "fixed":
        size = 0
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
    fit(model, tokenizer, training, held_out, args)
    after = probe(model, prompt)
    if torch.equal(before, after):
        raise RuntimeError("Training did not change the probe logits")
    model.save_pretrained(args.output)
    base = model.unload()
    reloaded = PeftModel.from_pretrained(base, args.output)
    torch.testing.assert_close(probe(reloaded, prompt), after)
    print(f"Verified reloaded adapter at {args.output}")
    if args.coconut:
        compare(reloaded, tokenizer, held_out, max_new_tokens=args.max_new_tokens,
                batch_size=16 if args.device == "cuda" else args.batch_size,
                recovery=args.curriculum == "continuous",
                max_digits=args.max_digits if args.curriculum != "fixed" else None,
                latents_per_step=args.latents_per_step)
    else:
        evaluate(reloaded, tokenizer, held_out, args.max_new_tokens)


if __name__ == "__main__":
    main()

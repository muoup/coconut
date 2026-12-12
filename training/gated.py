import json
from dataclasses import asdict
from random import Random

from data.dataset import weighted_batch
from model.gate import gate_predictions
from training.schedule import BatchPlan, draw_batch, placement
from training.trainer import train


def plans(rng, target, args, *, gate=False):
    depths = list(range(max(1, target - 2), min(target, args.max_depth) + 1))
    rng.shuffle(depths)
    for depth in depths:
        counts = [depth]
        if not gate and depth > 1:
            counts.append(rng.randrange(1, depth))
            rng.shuffle(counts)
        for count in counts:
            kind, hidden = placement(rng, depth, count, args.placement)
            yield BatchPlan(depth, hidden, args.latents_per_step, "gate" if gate else "train", target, kind)
    raise ValueError(f"Could not sample a batch at difficulty {target} ± {args.difficulty_epsilon}")


def gate_examples(rng, target, args, excluded):
    examples = []
    reserved = set()
    for _ in range(args.gate_size):
        choices = plans(rng, target, args, gate=True)
        _, batch, _ = draw_batch(rng, choices, args, excluded, reserved, size=1)
        excluded.add(batch[0].prompt)
        examples.extend(batch)
    return examples


def training_batches(rng, target, args, excluded, seen, tokenizer, stream, start, stop):
    for update in range(start + 1, stop + 1):
        for _ in range(args.accumulation):
            plan, examples, scores = draw_batch(rng, plans(rng, target, args), args, excluded, seen)
            record = dict(update=update, **asdict(plan), hidden_steps=plan.hidden_steps,
                          scores=scores, prompts=[e.prompt for e in examples])
            print(json.dumps(record), file=stream)
            yield weighted_batch(tokenizer, examples, plan.hidden, plan.latents_per_step, args.accumulator_weight)


def fit_gated(model, tokenizer, held_out, args, optimizer):
    training_rng = Random(args.seed + 1)
    gate_rng = Random(args.seed + 2)
    excluded = {e.prompt for e in held_out}
    seen = set()
    target = args.difficulty_start
    with (args.output / "schedule.jsonl").open("w") as schedule, (args.output / "gates.jsonl").open("w") as gates:
        for start in range(0, args.steps, args.gate_interval):
            stop = min(start + args.gate_interval, args.steps)
            examples = gate_examples(gate_rng, target, args, excluded | seen)
            excluded.update(e.prompt for e in examples)
            print(f"updates={start + 1}-{stop} difficulty={target}")
            batches = training_batches(training_rng, target, args, excluded, seen, tokenizer, schedule, start, stop)
            train(model, batches, args.accumulation, args.learning_rate, optimizer=optimizer,
                  per_example=True, offset=start, training_cache=args.training_cache)
            schedule.flush()
            predictions = gate_predictions(model, tokenizer, examples, args.latents_per_step, args.max_new_tokens)
            correct = sum(row["correct"] for row in predictions)
            passed = correct >= args.gate_pass
            next_target = min(target + int(passed), args.difficulty_end)
            record = dict(update=stop, difficulty=target, correct=correct, passed=passed,
                          next_difficulty=next_target, predictions=predictions)
            print(json.dumps(record), file=gates, flush=True)
            print(f"gate={stop} correct={correct}/{args.gate_size} passed={passed} next_difficulty={next_target}")
            if stop < args.steps:
                checkpoint = args.output / f"step-{stop:04d}"
                model.save_pretrained(checkpoint)
                (checkpoint / "run.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
            target = next_target

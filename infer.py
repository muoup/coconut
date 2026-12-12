import argparse
import json
import logging
import re
import sys
import warnings
from pathlib import Path

import torch
from transformers.utils import logging as transformers_logging

from data.arithmetic import DEPTH
from data.dataset import prompt_ids
from model.coconut import rollout
from model.inference import generate, load_model, prefix_embeddings


def checkpoint(adapter: Path, prompt: str = ""):
    config = json.loads((adapter / "adapter_config.json").read_text())
    metadata = adapter / "run.json"
    stage = None
    if not metadata.exists() and re.fullmatch(r"stage-\d+", adapter.name):
        metadata = adapter.parent / "run.json"
        stage = int(adapter.name.removeprefix("stage-"))
        if not 0 <= stage < DEPTH:
            raise ValueError(f"Unknown intermediate stage {stage}")
    run = json.loads(metadata.read_text()) if metadata.exists() else {}
    if stage is None:
        stage = DEPTH if run.get("coconut") else 0
    force_answer = stage == DEPTH
    if run.get("curriculum") in ("continuous", "gated"):
        expression = re.match(r"Evaluate ([0-9 ()+*-]+)\.", prompt)
        operations = len(re.findall(r"[+*-]", expression.group(1))) if expression else DEPTH
        stage = min(operations * run.get("latents_per_step", 1), run["max_latents"])
        force_answer = True
    source = run.get("model") or config.get("base_model_name_or_path")
    return source, stage, force_answer, run.get("max_new_tokens", 8)


@torch.inference_mode()
def respond(model, tokenizer, prompt, depth, force_answer, limit):
    ids = torch.tensor(prompt_ids(tokenizer, prompt), device=model.device)
    history = torch.cat(rollout(model, [ids], depth)) if depth else None
    prefix = prefix_embeddings(model, tokenizer, ids, history, force_answer=force_answer)
    output = generate(model, tokenizer, [prefix], limit)[0]
    complete = output[-1] == tokenizer.eos_token_id
    if complete:
        output = output[:-1]
    return tokenizer.decode(output, skip_special_tokens=False), len(output), complete


def format_response(text: str, depth: int, count: int, complete: bool) -> str:
    track = "──".join(["◆"] * depth)
    latent = f"{track}  {depth} latent" if depth else "0 latent"
    generated = f"{count} generated token" + ("" if count == 1 else "s")
    end = "EOS" if complete else "token limit"
    body = text.replace("</think>", "\n\n", 1).strip()
    return f"{latent}  ·  {generated}  ·  {end}\n\n{body}"


def main():
    parser = argparse.ArgumentParser(description="Generate one greedy response from an LFM3 adapter.")
    parser.add_argument("prompt")
    parser.add_argument("--adapter", type=Path, required=True, help="Run directory or stage-N subdirectory")
    parser.add_argument("--model", help="Override the checkpoint's base model path or Hub ID")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--mode", choices=["auto", "direct", "explicit"], default="auto",
                        help="Follow training stage, force an immediate answer, or allow written reasoning")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--raw", action="store_true", help="Print only the original decoded response")
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    try:
        source, stage, force_answer, answer_limit = checkpoint(args.adapter, args.prompt)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    source = args.model or source
    if not source:
        parser.error("Missing base model, specify --model")
    if not Path(source).exists() and (Path(__file__).parent / source).exists():
        source = str(Path(__file__).parent / source)
    depth = stage if args.mode == "auto" else 0
    if args.mode != "auto":
        force_answer = args.mode == "direct"
    limit = args.max_new_tokens or (answer_limit if force_answer else 256)
    logging.getLogger("transformers.integrations.hub_kernels").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch(\.|$)")
    transformers_logging.disable_progress_bar()
    model, tokenizer = load_model(source, args.device, args.adapter)
    text, count, complete = respond(model, tokenizer, args.prompt, depth, force_answer, limit)
    print(text if args.raw else format_response(text, depth, count, complete))
    if args.raw and not complete:
        print(f"Response reached the {limit}-token limit.", file=sys.stderr)


if __name__ == "__main__":
    main()

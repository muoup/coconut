import argparse
from pathlib import Path

from model.inference import generate
from model.lfm3 import load_export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--uncached", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Use a positive limit")
    model, encoder, layout, settings = load_export(args.adapter, args.device)
    result = generate(model, encoder, [args.prompt], layout, args.limit or settings["limit"],
                      cached=not args.uncached)
    tokens = result.tokens[0]
    complete = tokens[-1] == encoder.eos
    used = len(result.states[0]) if isinstance(result.states, list) else layout.latents
    print(f"latents={used} generated={len(tokens)} positions={result.positions} eos={complete}")
    print(encoder.tokenizer.decode(tokens[:-1] if complete else tokens, skip_special_tokens=False))


if __name__ == "__main__":
    main()

import torch

from data.arithmetic import DEPTH
from data.dataset import collate, encode
from training.trainer import train


def fit(model, tokenizer, examples, args):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    stages = range(DEPTH + 1) if args.coconut else [None]
    for stage in stages:
        rows = [encode(tokenizer, example, stage) for example in examples]
        batches = [
            collate(rows[i:i + args.batch_size], tokenizer.pad_token_id)
            for i in range(0, len(rows), args.batch_size)
        ]
        for epoch in range(args.epochs_per_stage):
            print(f"stage={stage or 0} epoch={epoch + 1} examples={len(rows)}")
            train(model, batches, args.accumulation, args.learning_rate,
                  stage=stage or 0, optimizer=optimizer)
        if args.coconut and stage < DEPTH:
            model.save_pretrained(args.output / f"stage-{stage}")

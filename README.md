# Coconut on LFM3

This PyTorch playground trains LoRA adapters on `LiquidAI/LFM3-1.7B`. The first experiment asks whether continuous states can replace a compact written trace and carry intermediate information between steps. The backbone and tokenizer stay unchanged.

## Colab

1. Run `python -m experiment.bundle` from the repository root. The archive contains Python sources, tests and requirements.
2. Open [colab.ipynb](colab.ipynb) on a GPU with native BF16. Run setup and upload `.local/coconut-source.zip`.
3. Choose a new run name. The notebook defaults to a five-minute MuSiQue smoke test and stores runs under `MyDrive/coconut`. The timer starts after base model and dataset preparation. The limit is checked between optimizer updates. Allow time for the last validation, interventions and checkpoint write.
4. Rerun the training cell to continue. On a new VM upload the run's `source.zip`, remount Drive and use the same name. Run the final sync cell before disconnecting.

The notebook retains Colab's CUDA build of PyTorch. Local versions are in [requirements.txt](requirements.txt).

## MuSiQue smoke test

[The experiment](experiments/musique.py) uses one LFM3-1.7B LoRA adapter, three latent positions and eight examples per update. The first run fetches the pinned [MuSiQue answerable files](https://huggingface.co/datasets/dgslibisey/MuSiQue) from Hugging Face. Resume reads the saved examples. Training uses 1,024 distinct short two-hop questions. Validation and test use disjoint subsets of the development split with 16 and 64 questions. Each prompt includes only the two shuffled supporting paragraphs, capped at 320 tokens by dropping long examples. Answer and bridge limits are 12 tokens each, including EOS for the answer.

- The teacher sees the annotated first-hop answer inside `<think>`. During training its input stops at `</think>`. The student reads the same prompt with three latent vectors instead of the hint. There is no written warmup.
- The loss adds answer cross-entropy per target token to mean cosine distance per example at the end-of-thought boundary. Gradients flow through the student only. Both passes share weights, so the teacher changes after each update.
- A small linear layer chooses a scalar gate from each hidden direction. Output norm is `embedding_norm * (hidden_norm / embedding_norm) ** gate`. The gate starts at 0.15. Values near zero approximate fixed normalization and values near one preserve the raw norm. Keep `feedback.safetensors` alongside exported PEFT weights and `reasoning.json`.
- Compare validation `teacher_nll` with `answer_nll` to see whether the gold hint helps. Both sum answer token losses, including EOS, then average over questions. Score uses normalized exact match against the supplied answers and aliases and requires EOS. A single question changes accuracy by 6.25 percentage points.
- On timeout, the runner checks normal, deleted and shuffled feedback and exports current weights to `learned/preview`. The checkpoint in `learned/latest.pt` resumes training. Only scheduled validations every 20 updates and the last update count toward best-model selection. Training stops at 128 updates. A smoke test can reveal numerical or data problems. Claims about reasoning or speed need a larger comparison against independently trained baselines.

## Local commands

```sh
python -m unittest discover -s tests
python train.py --experiment musique --output runs/musique-smoke --device cuda --minutes 5
python train.py --experiment traversal --output runs/pilot --device cuda --minutes 30
python train.py --resume runs/pilot --device cuda --minutes 30
```

Select individual branches with `--arms raw normalized`. The runner includes their shared prerequisites. Use `--model` for a local LFM3 directory. The default device is CPU with float32 weights. CUDA uses BF16.

To branch from a saved stage with a fresh optimizer, choose an existing adapter folder. The initialization and destination must use the same base revision and LoRA configuration.

```sh
python train.py --experiment traversal --output runs/branch --arms normalized \
    --initialize runs/pilot/warmup/explicit --device cuda
python evaluate.py runs/pilot/normalized/full --controls --benchmark 16 --device cuda
python infer.py runs/pilot/normalized/full "Your prompt" --device cuda
```

The example paths assume the named stages ran. Each branch writes `result.json` with its status, a directory per finished stage, and `export/` with the best adapter from the last attempted stage. A stopped branch may still require a written continuation. Inspect `reasoning.json` for its exact layout. Keep this file with the PEFT weights for inference. The suite's `latest.pt` files hold training state, including data order, RNGs and log offsets. After an interrupted write, resume rolls back logs to the last saved update.

## Reading a run

- [Traversal](experiments/traversal.py) samples eight-node cycles with shuffled declarations. A four-hop answer needs three intermediate symbols. Splits exclude repeated mappings, even if the start or declaration order changes.
- The warmup checks memorization on 32 examples, then written validation accuracy. The raw, normalized and pause branches progressively replace one letter per stage before reducing the fully hidden budget to two positions and then one. Normalization uses the median embedding norm of training traces. Pause positions use a fixed period token.
- Direct, explicit and fixed-pause baselines start from separate fresh adapters with the same sample order and update cap. The staged branches inherit the warmup. Early stopping can change actual training costs. Compare matched stages, exposure and updates before interpreting differences.
- [Arithmetic](experiments/arithmetic.py) retains a four-operation regression task. A new Python experiment exports a `Suite`. Its task provides sampling and scoring. An `Example` needs only a prompt and answer for direct or fully latent training. Written layouts require traces. Recovery and counterfactual tests are optional task methods.

Each branch records `metrics.jsonl` and `predictions.jsonl`. Prediction row numbers index the corresponding saved split. Overfit rows index the start of the training set. Training never consults test results. Use `evaluate.py ... --split test --output runs/final-evaluation` after selecting the checkpoint.

**Recovery** measures the first visible continuation. In traversal this is the next letter, in arithmetic the running total. Check trace accuracy and final accuracy alongside it. Answer NLL is summed over the gold answer and EOS, conditioning on any gold written suffix.

**Interventions** delete, zero, shuffle or average latent histories, or replace a single position and recompute its descendants. For traversal, swap-k predicts where the recipient's mapping would take the donor's state at hop k. Only pairs with three distinct answers contribute to the counterfactual and donor match rates. Under compression, hop alignment is a hypothesis.

**Benchmarking** uses warmed batch-one greedy decoding. Timings include prompt encoding and output token transfer. First-answer latency counts only sequences that begin an answer. Extra peak CUDA memory is measured above the loaded model and any resident training state. Compare latency with accuracy, truncation and total layer positions. Fewer visible tokens alone do not establish a speedup.

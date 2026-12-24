# Coconut on LFM3

This PyTorch playground trains LoRA adapters on `LiquidAI/LFM3-1.7B`. The first experiment asks whether continuous states can replace a compact written trace and carry intermediate information between steps. The backbone and tokenizer stay unchanged.

## Colab

1. Run `python -m experiment.bundle` from the repository root. The archive contains Python sources, tests and requirements.
2. Open [colab.ipynb](colab.ipynb) on a GPU with native BF16. Run setup and upload `.local/coconut-source.zip`.
3. Choose a new run name. The notebook defaults to the three-hour progressive experiment and stores runs under `MyDrive/coconut`. The timer starts after base model and dataset preparation. The limit is checked between optimizer updates. Allow time for the last validation, interventions and checkpoint write.
4. Press the training cell’s stop button once to pause. Wait for `Checkpoint saved` and `Suite paused` before disconnecting. Rerun the training cell to continue. On a new VM upload the run's `source.zip`, remount Drive and use the same name. Run the final sync cell before disconnecting.

The notebook retains Colab's CUDA build of PyTorch. Local versions are in [requirements.txt](requirements.txt).

## Progressive Coconut

[The progressive experiment](experiments/progressive.py) revisits 768 training questions across stages so each can appear in written, partial and fully latent form within the Colab budget. The pool contains 512 OpenThink, 192 MuSiQue and 64 traversal questions. Validation uses 96 separate questions and the reserved test split has 480. Start with `progressive-001` or another new directory. The existing `mixed` experiment is still available.

- **Updates 1–100** train the written trace followed by the answer.
- **101–200, 201–300 and 301–400** target hidden fractions of 10–35%, 30–65% and 60–90%. The sampler draws a reproducible fraction per example and uses the same random percentile across stages. The split snaps to the closest internal step boundary by token count. This leaves at least one step to write. A two-step trace has only one possible split.
- **401–1,200** replace the entire trace and train the stop head. The budget ends after 180 cumulative minutes even if fewer updates finish.

The model computes one latent slot per two removed tokens, rounded up and capped at 64. The first four stages add the mean loss on remaining written tokens and `</think>` to the mean loss on answer tokens and EOS. Each mean spans the whole optimizer update. No loss targets the hidden prefix. The final stage uses answer CE plus 0.2 × stop loss. The same adapter, gate, optimizer and cosine schedule continue across stages. There is no teacher or KL term.

OpenThink retains the reasoning body up to 96 tokens, removes the final-answer footer and splits at sentence, line and selected clause boundaries. A derivation can contain its answer. MuSiQue supplies the first subquestion, the bridge answer and the second subquestion with the bridge inserted. Traversal uses its three intermediate letters. Different filtering and traces mean that comparisons to `mixed` are exploratory.

### Reading progressive validation

Through update 400 the continuation probe uses the midpoint of the stage's target range, snapped per question. The student gets the prompt and computes its own prefix vectors. The probe scores the remaining gold tokens with teacher forcing. `recovery` requires correct greedy predictions for every token of the first remaining step. `first_step_ce` averages each question's mean token loss on that step. `conditional_answer_nll` includes the gold suffix as context, so it can be optimistic. Compare intact and shuffled states at the same checkpoint. Positive `shuffle_first_step_increase` indicates harm on the fraction with a same-source, same-length donor.

The first fully latent validation is at update 500. It uses normal generation and the four controls described below. Only normal accuracy selects the best full-stage adapter. Earlier stages select on recovery and export a written continuation with a fixed preview budget of 0, 6, 10 or 14 slots for prompt-only inference. The annotated probe in `evaluate.py` still uses per-example lengths.

## Mixed reasoning

[The mixed run](experiments/mixed.py) trains one shared LoRA adapter on LFM3-1.7B. Use a new run name such as `mixed-joint-001`. To resume an older experiment, use the source archive saved with its checkpoint.

- [OpenThink](https://huggingface.co/datasets/slmconsortium/OpenThink) contributes 12,000 short-answer examples. We keep agreement-checked rows, remove the final-answer section and concluding sentence, and stop before earlier literal answer occurrences. Paraphrases can still give away the answer.
- MuSiQue contributes 4,500 two-hop questions. A random distractor joins the two shuffled supporting paragraphs. Prompts are capped at 448 tokens.
- Traversal contributes 1,500 four-hop problems. The teacher sees the three intermediate letters.

The teacher reads the supplied hint. The student substitutes recurrent vectors. Both predict the answer immediately after `</think>`. The training loss is student answer CE + 0.3 × teacher answer CE + 0.1 × KL + 0.2 × stop loss. Only answer tokens and EOS contribute to CE and KL. The KL term uses temperature 2 and detached teacher predictions. The teacher backward pass runs first so the student can reuse activation memory. Both passes contribute to one optimizer update. Base weights stay frozen.

The target is one slot per two **hint** tokens, rounded up. The first 400 updates sample questions requiring up to 16 slots. The next 1,850 allow up to 64. Validation and exports use the active stage cap. Microbatches group equal lengths, with up to eight questions per optimizer update. The gate and stop head use RMS-scaled directions with learning rates of 0.0001 and 0.0003 respectively. The gate starts at 0.15 and is capped at 0.4.

Every 100 updates and at stage ends, the runner evaluates 96 held-out questions. The test split has 480. Only normal accuracy selects the best adapter per stage.

- **Normal** uses the learned stop decision. Compare `mean_latent_slots` with `target_slots`, `slot_mae` and `at_cap`. Training logs report the mean stop probability at final and earlier slots. Diagnostic updates log per-slot gradient norms before and after clipping on the first microbatch.
- **Oracle** uses the target length, including the stage cap, and computes the student's own latent states. Only the length comes from the annotation. This diagnostic measures the effect of supplying the training budget. It cannot establish optimal depth or deployment accuracy. `target_clipped` is the fraction of questions whose uncapped target exceeds the stage cap.
- **Shuffled** and **oracle_shuffled** exchange complete histories within the same source and length. Unmatched rows keep their states. `shuffle_coverage` reports the fraction exchanged. Positive `shuffle_nll_increase` and `shuffle_accuracy_drop` indicate harm from shuffling among exchanged rows, relative to the corresponding intact run.
- **Deleted** removes all slots. Compare it to normal to check whether extra computation helps.

A pause saves `learned/latest.pt` and inference weights in `learned/preview`. The best adapter from the latest evaluated stage goes to `learned/export`. A crash can lose work since the last save. The mixed experiment stops after 180 cumulative minutes or 2,250 updates. The time budget includes validation and excludes setup and paused time. The last operation and writes can run past the deadline. Set `minutes` lower for a shorter session. A terminal `timed_out` run has used its budget.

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
python train.py --experiment progressive --output runs/progressive-001 --device cuda
python train.py --resume runs/progressive-001 --device cuda
python train.py --experiment mixed --output runs/mixed-joint-001 --device cuda
python train.py --resume runs/mixed-joint-001 --device cuda
python train.py --experiment musique --output runs/musique-smoke --device cuda --minutes 5
python train.py --experiment traversal --output runs/pilot --device cuda --minutes 30
python train.py --resume runs/pilot --device cuda --minutes 30
```

Press Ctrl+C once during CLI training for a graceful pause. Select individual branches with `--arms raw normalized`. The runner includes their shared prerequisites. Use `--model` for a local LFM3 directory. The default device is CPU with float32 weights. CUDA uses BF16.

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

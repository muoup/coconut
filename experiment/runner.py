import json
import random
from pathlib import Path
from time import perf_counter

import torch

from evaluation.benchmark import benchmark
from evaluation.continuation import evaluate_continuations
from evaluation.evaluate import evaluate
from experiment.metrics import Recorder, environment, read_split, write_json
from model.lfm3 import LFM3, load_feedback
from reasoning.continuation import continuation_batch, continuations
from reasoning.feedback import Feedback
from training import checkpoint
from training.curriculum import Progress, Sampler
from training.trainer import Trainer


class Run:
    def __init__(self, root, config, suite, arm, base, encoder, initialize):
        self.config = config
        self.suite = suite
        self.arm = arm
        self.path = root / arm.name
        self.path.mkdir(exist_ok=True)
        self.recorder = Recorder(self.path)
        self.encoder = encoder
        self.train = read_split(root, "train")
        self.validation = read_split(root, "validation")
        random.seed(suite.seed)
        torch.manual_seed(suite.seed)
        self.latest = self.path / "latest.pt"
        self.model = LFM3.trainable(base, suite.rank, None if self.latest.exists() else initialize,
                                    lora_dropout=suite.lora_dropout)
        halting = any(s.layout.adaptive for s in arm.stages)
        calibrated = Feedback.calibrated(self.model, encoder, self.train[:32],
                                         learned=arm.gate_lr is not None,
                                         max_gate=arm.max_gate, halting=halting,
                                         latent_grad_clip=arm.latent_grad_clip, rms_features=arm.rms_features)
        if arm.normalize or arm.gate_lr is not None or halting:
            self.model.feedback = calibrated
        elif arm.latent_grad_clip is not None:
            self.model.feedback.latent_grad_clip = arm.latent_grad_clip
        if (arm.gate_lr is not None or halting) and initialize and not self.latest.exists():
            settings = json.loads((Path(initialize) / "reasoning.json").read_text())
            if settings.get("learned") or settings.get("halting"):
                self.model.feedback = load_feedback(Path(initialize), settings, self.model,
                                                    rms_features=arm.rms_features)
                self.model.feedback.latent_grad_clip = arm.latent_grad_clip
        total_steps = sum(s.updates for s in arm.stages) if suite.warmup else 0
        self.trainer = Trainer(self.model, suite.learning_rate, suite.cached,
                               gate_lr=arm.gate_lr, alignment_weight=arm.alignment_weight,
                               kl_weight=arm.kl_weight, kl_temperature=arm.kl_temperature,
                               teacher_ce_weight=arm.teacher_ce_weight, stop_lr=arm.stop_lr,
                               stop_weight=arm.stop_weight, warmup=suite.warmup, total_steps=total_steps)
        self.progress = Progress()
        self.best = None
        sampler_state = None
        if self.latest.exists():
            self.progress, sampler_state, self.best = checkpoint.resume(self.latest, self.trainer, self.recorder)
        else:
            self.recorder.restore({})
            write_json(self.path / "environment.json", dict(environment(self.model), embedding_norm=calibrated.scale))
        self.sampler = self.new_sampler()
        if sampler_state:
            self.sampler.restore(sampler_state)

    @property
    def stage(self):
        return self.arm.stages[self.progress.stage]

    def new_sampler(self):
        examples = self.train[:self.stage.overfit] if self.stage.overfit else self.train
        layout = self.stage.layout
        if self.stage.max_target_slots is not None:
            examples = [e for e in examples if layout.target_slots(e, self.encoder) <= self.stage.max_target_slots]
            if not examples:
                raise ValueError("No training examples match max_target_slots")
        seed = self.suite.seed + 1 + self.progress.stage
        if self.stage.prefix:
            plans = continuations(examples, self.encoder, layout, self.stage.prefix, seed=self.suite.seed)
            return Sampler(plans, seed, bucket=lambda p: p.slots)
        bucket = (lambda e: layout.target_slots(e, self.encoder)) if layout.adaptive else None
        return Sampler(examples, seed, bucket=bucket)

    def teacher_mode(self):
        if self.arm.teacher_ce_weight:
            return True
        if self.arm.kl_weight:
            return "frozen"
        return bool(self.arm.alignment_weight)

    def distill_mode(self):
        if self.arm.kl_weight or self.arm.teacher_ce_weight:
            return "kl"
        return bool(self.arm.alignment_weight)

    def event(self, split, **kwargs):
        return dict(arm=self.arm.name, stage=self.stage.name, update=self.progress.update, split=split, **kwargs)

    def evaluation(self, examples, controls):
        stage = self.stage
        suite = self.suite
        if stage.prefix:
            return evaluate_continuations(self.model, self.encoder, examples, stage, suite.eval_batch_size,
                                          controls="shuffled" in controls)
        return evaluate(self.model, self.encoder, suite.task, examples, stage.inference_layout, suite.limit,
                        suite.eval_batch_size, teacher=self.teacher_mode(), controls=controls)

    def validate(self, stopping):
        suite = self.suite
        stage = self.stage
        examples = self.train[:stage.overfit] if stage.overfit else self.validation
        split = "overfit" if stage.overfit else "validation"
        results = self.evaluation(examples, suite.validation_controls)
        condition, normal, rows = next(results)
        self.recorder.record(self.event(split, condition=condition), normal, rows)
        while suite.validation_controls and not stopping():
            result = next(results, None)
            if result is None:
                break
            condition, metrics, rows = result
            self.recorder.record(self.event(split, condition=condition), metrics, rows)
        return normal

    def export(self, path, stage, update):
        limit = self.suite.limit
        if stage.prefix:
            limit += stage.layout.max_slots * stage.layout.compression + 1
        self.model.export(path, stage.inference_layout, self.config["source"], self.config["revision"],
                          answer_prefix=self.encoder.answer_prefix,
                          experiment=self.config["experiment"], arm=self.arm.name, stage=stage.name,
                          update=update, limit=limit)

    def finish_stage(self, stage):
        suite = self.suite
        progress = self.progress
        latest = None
        if self.best["update"] != progress.update:
            latest = checkpoint.snapshot(self.model)
            checkpoint.restore_weights(self.model, self.best["adapter"])
        self.export(self.path / stage.name, stage, self.best["update"])
        if not stage.overfit:
            event = dict(arm=self.arm.name, stage=stage.name, update=self.best["update"])
            if not stage.prefix and stage.layout.latents and not suite.validation_controls:
                results = evaluate(self.model, self.encoder, suite.task, self.validation, stage.inference_layout,
                                   suite.limit, suite.eval_batch_size, controls=True, prefixes=True)
                for condition, metrics, rows in results:
                    if condition != "normal":
                        self.recorder.record(dict(**event, split="validation", condition=condition), metrics, rows)
            if suite.benchmark_size:
                prompts = [e.prompt for e in self.validation[:suite.benchmark_size]]
                metrics = benchmark(self.model, self.encoder, prompts, stage.inference_layout, suite.limit)
                self.recorder.record(dict(**event, split="benchmark"), metrics)
        if progress.status != "running":
            self.export(self.path / "export", stage, self.best["update"])
        else:
            self.sampler = self.new_sampler()
        if latest is not None:
            checkpoint.restore_weights(self.model, latest)
        self.best = None

    def preview(self):
        suite = self.suite
        results = self.evaluation(self.validation, suite.preview_controls)
        for condition, metrics, rows in results:
            if condition in ("normal", "continuation") and self.progress.step % suite.interval == 0:
                continue
            self.recorder.record(self.event("validation", condition=condition), metrics, rows)
        self.export(self.path / "preview", self.stage, self.progress.update)

    def train_step(self):
        suite = self.suite
        progress = self.progress
        start = perf_counter()
        batches = []
        for _ in range(suite.accumulation):
            rows = self.sampler.draw(suite.batch_size)
            if self.stage.prefix:
                batches.append(continuation_batch(self.encoder, rows))
            else:
                batches.append(self.encoder.batch(rows, self.stage.layout, distill=self.distill_mode()))
        progress.step += 1
        progress.update += 1
        progress.pending_validation = progress.step % suite.interval == 0 or progress.step == self.stage.updates
        metrics = self.trainer.step(batches, diagnose=progress.pending_validation or progress.step == 1)
        metrics["seconds"] = perf_counter() - start
        self.recorder.record(self.event("train"), metrics)

    def fit(self, deadline, pause=None):
        suite = self.suite
        progress = self.progress
        initial_update = progress.update
        budget = suite.max_minutes * 60 if suite.max_minutes else None
        if budget:
            origin = perf_counter() - progress.elapsed
            print(f"Remaining training budget {max(0, budget - progress.elapsed) / 60:.1f} minutes", flush=True)

        def stopping():
            now = perf_counter()
            if budget:
                progress.elapsed = now - origin
                if progress.elapsed >= budget:
                    return True
            return now >= deadline or (pause is not None and pause())

        def save():
            if budget:
                progress.elapsed = perf_counter() - origin
            checkpoint.save(self.latest, self.trainer, progress, self.sampler, self.recorder, self.best)

        while progress.status == "running":
            if stopping():
                expired = budget and progress.elapsed >= budget
                if expired:
                    progress.status = "timed_out"
                advanced = progress.update > initial_update and progress.step
                if suite.preview_controls and advanced and not (pause and pause()):
                    self.preview()
                save()
                print(f"Checkpoint saved at update {progress.update} in {self.latest}", flush=True)
                if budget and progress.update:
                    trained = self.stage if progress.step else self.arm.stages[progress.stage - 1]
                    self.export(self.path / "preview", trained, progress.update)
                if not expired:
                    return "paused"
                break
            if not progress.pending_validation:
                self.train_step()
                continue
            stage = self.stage
            metrics = self.validate(stopping)
            progress.pending_validation = False
            last = progress.stage == len(self.arm.stages) - 1
            improved = progress.observe(stage, metrics, suite.patience, last)
            if improved:
                self.best = dict(adapter=checkpoint.snapshot(self.model), update=progress.update)
                if budget:
                    self.export(self.path / "export", stage, progress.update)
            if progress.status != "running" or stage != self.stage:
                self.finish_stage(stage)
            save()
        write_json(self.path / "result.json", dict(status=progress.status, stage=self.stage.name,
                                                   updates=progress.update, elapsed=progress.elapsed))
        return progress.status


def run_suite(root, config, suite, base, encoder, deadline, pause=None):
    for arm in suite.arms:
        if arm.name not in config["arms"]:
            continue
        path = root / arm.name
        if (path / "result.json").exists():
            continue
        if perf_counter() >= deadline:
            return "paused"
        initialize = config["initialize"]
        if arm.parent and not initialize:
            parent = root / arm.parent
            result = json.loads((parent / "result.json").read_text())
            if result["status"] != "complete":
                path.mkdir(exist_ok=True)
                write_json(path / "result.json", dict(status="skipped", parent=arm.parent))
                print(f"Skipping {arm.name}, {arm.parent} did not pass")
                continue
            initialize = parent / "export"
        run = Run(root, config, suite, arm, base, encoder, initialize)
        status = run.fit(deadline, pause)
        base = run.model.adapter.unload()
        del run
        print(arm.name, status)
        if status in ("paused", "timed_out"):
            return status
    return "finished"

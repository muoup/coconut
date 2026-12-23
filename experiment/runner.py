import json
import random
from time import perf_counter

import torch

from evaluation.benchmark import benchmark
from evaluation.evaluate import evaluate
from experiment.metrics import Recorder, environment, read_split, write_json
from model.lfm3 import LFM3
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
        self.model = LFM3.trainable(base, suite.rank, None if self.latest.exists() else initialize)
        self.trainer = Trainer(self.model, suite.learning_rate, suite.cached)
        self.progress = Progress()
        self.best = None
        sampler_state = None
        if self.latest.exists():
            self.progress, sampler_state, self.best = checkpoint.resume(self.latest, self.trainer, self.recorder)
        else:
            self.recorder.restore({})
            calibrated = Feedback.calibrated(self.model, encoder, self.train[:32])
            if arm.normalize:
                self.model.feedback = calibrated
            write_json(self.path / "environment.json", dict(environment(self.model), embedding_norm=calibrated.scale))
        self.sampler = self.new_sampler()
        if sampler_state:
            self.sampler.restore(sampler_state)

    @property
    def stage(self):
        return self.arm.stages[self.progress.stage]

    def new_sampler(self):
        examples = self.train[:self.stage.overfit] if self.stage.overfit else self.train
        return Sampler(examples, self.suite.seed + 1 + self.progress.stage)

    def event(self, split, **kwargs):
        return dict(arm=self.arm.name, stage=self.stage.name, update=self.progress.update, split=split, **kwargs)

    def validate(self):
        suite = self.suite
        stage = self.stage
        examples = self.train[:stage.overfit] if stage.overfit else self.validation
        split = "overfit" if stage.overfit else "validation"
        results = evaluate(self.model, self.encoder, suite.task, examples, stage.layout, suite.limit,
                           suite.eval_batch_size)
        _, metrics, rows = next(results)
        self.recorder.record(self.event(split, condition="normal"), metrics, rows)
        return metrics

    def export(self, path, stage):
        self.model.export(path, stage.layout, self.config["source"], self.config["revision"],
                          experiment=self.config["experiment"], arm=self.arm.name, stage=stage.name,
                          update=self.best["update"], limit=self.suite.limit)

    def finish_stage(self, stage):
        suite = self.suite
        progress = self.progress
        latest = None
        if self.best["update"] != progress.update:
            latest = checkpoint.snapshot(self.model)
            checkpoint.restore_weights(self.model, self.best["adapter"])
        self.export(self.path / stage.name, stage)
        if not stage.overfit:
            event = dict(arm=self.arm.name, stage=stage.name, update=self.best["update"])
            if stage.layout.latents:
                results = evaluate(self.model, self.encoder, suite.task, self.validation, stage.layout,
                                   suite.limit, suite.eval_batch_size, controls=True, prefixes=True)
                for condition, metrics, rows in results:
                    if condition != "normal":
                        self.recorder.record(dict(**event, split="validation", condition=condition), metrics, rows)
            if suite.benchmark_size:
                prompts = [e.prompt for e in self.validation[:suite.benchmark_size]]
                metrics = benchmark(self.model, self.encoder, prompts, stage.layout, suite.limit)
                self.recorder.record(dict(**event, split="benchmark"), metrics)
        if progress.status != "running":
            self.export(self.path / "export", stage)
        else:
            self.sampler = self.new_sampler()
        if latest is not None:
            checkpoint.restore_weights(self.model, latest)
        self.best = None

    def fit(self, deadline):
        suite = self.suite
        progress = self.progress
        while progress.status == "running":
            stage = self.stage
            if perf_counter() >= deadline:
                checkpoint.save(self.latest, self.trainer, progress, self.sampler, self.recorder, self.best)
                return "paused"
            start = perf_counter()
            batches = [self.encoder.batch(self.sampler.draw(suite.batch_size), stage.layout)
                       for _ in range(suite.accumulation)]
            progress.step += 1
            progress.update += 1
            due = progress.step % suite.interval == 0 or progress.step == stage.updates
            metrics = self.trainer.step(batches, diagnose=due or progress.step == 1)
            metrics["seconds"] = perf_counter() - start
            self.recorder.record(self.event("train"), metrics)
            if not due:
                continue
            metrics = self.validate()
            last = progress.stage == len(self.arm.stages) - 1
            improved = progress.observe(stage, metrics, suite.patience, last)
            if improved:
                self.best = dict(adapter=checkpoint.snapshot(self.model), update=progress.update)
            if progress.status != "running" or stage != self.stage:
                self.finish_stage(stage)
            checkpoint.save(self.latest, self.trainer, progress, self.sampler, self.recorder, self.best)
        write_json(self.path / "result.json", dict(status=progress.status, stage=self.stage.name,
                                                   updates=progress.update))
        return progress.status


def run_suite(root, config, suite, base, encoder, deadline):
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
        status = run.fit(deadline)
        base = run.model.adapter.unload()
        del run
        print(arm.name, status)
        if status == "paused":
            return status
    return "finished"

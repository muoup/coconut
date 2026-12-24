from dataclasses import dataclass, replace
from importlib import import_module

from reasoning.continuation import Prefix
from reasoning.layout import Layout
from tasks.task import Task


@dataclass(frozen=True)
class Stage:
    name: str
    layout: Layout
    updates: int
    threshold: float | None = None
    metric: str = "accuracy"
    overfit: int = 0
    max_target_slots: int | None = None
    prefix: Prefix | None = None

    def __post_init__(self):
        if self.updates < 1 or self.overfit < 0:
            raise ValueError("Invalid stage budget")
        if self.threshold is not None and not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        if self.prefix and self.metric != "recovery":
            raise ValueError("Continuation stages select checkpoints by recovery")
        if self.prefix and (not self.layout.adaptive or self.prefix.preview_slots > self.layout.max_slots):
            raise ValueError("Prefix training requires an adaptive budget")
        if self.max_target_slots is not None and (
            not self.layout.adaptive or not self.layout.min_slots <= self.max_target_slots <= self.layout.max_slots
        ):
            raise ValueError("Stage cap must fit the adaptive layout")

    @property
    def inference_layout(self):
        if self.prefix:
            return Layout(self.prefix.preview_slots, written_from=0)
        if self.max_target_slots is None:
            return self.layout
        return replace(self.layout, max_slots=self.max_target_slots)


@dataclass(frozen=True)
class Arm:
    name: str
    stages: tuple[Stage, ...]
    parent: str | None = None
    normalize: bool = False
    gate_lr: float | None = None
    max_gate: float = 0.4
    latent_grad_clip: float | None = None
    alignment_weight: float = 0.0
    kl_weight: float = 0.0
    kl_temperature: float = 2.0
    stop_weight: float = 0.0
    teacher_ce_weight: float = 0.0
    stop_lr: float | None = None
    rms_features: bool = False

    def __post_init__(self):
        if self.gate_lr is not None and (self.gate_lr <= 0 or self.normalize):
            raise ValueError("Choose a positive gate learning rate or fixed normalization")
        if not 0 < self.max_gate <= 1:
            raise ValueError("Max gate must be in (0, 1]")
        if self.latent_grad_clip is not None and self.latent_grad_clip <= 0:
            raise ValueError("Latent gradient clip must be positive")
        if self.stop_lr is not None and (self.stop_lr <= 0 or not self.stop_weight):
            raise ValueError("A separate stop learning rate requires positive rate and halting loss")
        if min(self.alignment_weight, self.kl_weight, self.stop_weight, self.teacher_ce_weight) < 0:
            raise ValueError("Loss weights must be nonnegative")
        if self.kl_temperature <= 0:
            raise ValueError("KL temperature must be positive")
        answer_teacher = self.kl_weight or self.teacher_ce_weight
        if self.alignment_weight and answer_teacher:
            raise ValueError("Choose alignment or answer distillation")
        if (self.alignment_weight or answer_teacher) and any(
            s.prefix or not s.layout.latents or s.layout.written_from is not None for s in self.stages
        ):
            raise ValueError("Distillation requires a fully latent student")
        if self.stop_weight and any(not s.layout.adaptive for s in self.stages):
            raise ValueError("Halting loss requires an adaptive layout")


@dataclass(frozen=True)
class Suite:
    task: Task
    arms: tuple[Arm, ...]
    seed: int = 42
    train_size: int = 2048
    validation_size: int = 64
    test_size: int = 256
    interval: int = 20
    patience: int = 2
    batch_size: int = 2
    accumulation: int = 4
    eval_batch_size: int = 16
    learning_rate: float = 1e-4
    rank: int = 16
    lora_dropout: float = 0.0
    warmup: int = 0
    limit: int = 12
    cached: bool = True
    benchmark_size: int = 4
    preview_controls: tuple[str, ...] = ()
    validation_controls: tuple[str, ...] = ()
    max_minutes: int | None = None

    def __post_init__(self):
        if self.max_minutes is not None and (self.max_minutes <= 0 or len(self.arms) != 1):
            raise ValueError("Cumulative time limits require one arm and a positive budget")
        if min(self.validation_size, self.test_size) < 2:
            raise ValueError("Controls require at least two held-out examples")
        if min(self.train_size, self.interval, self.patience, self.batch_size, self.accumulation,
               self.eval_batch_size, self.learning_rate, self.rank, self.limit) <= 0:
            raise ValueError("Use positive sizes, learning rate and limits")
        if not 0 <= self.lora_dropout < 1 or self.warmup < 0:
            raise ValueError("Invalid dropout or warmup")
        if self.benchmark_size < 0 or not self.arms:
            raise ValueError("Use a nonnegative benchmark size and at least one arm")
        names = set()
        for arm in self.arms:
            if arm.name in names or arm.parent and arm.parent not in names:
                raise ValueError("Give arms distinct names and define parents before branches")
            if not arm.stages or any(s.overfit > self.train_size for s in arm.stages):
                raise ValueError("Invalid stages")
            if len({s.name for s in arm.stages}) != len(arm.stages):
                raise ValueError("Use distinct stage names within each arm")
            names.add(arm.name)


def experiment(name):
    return import_module(f"experiments.{name}").suite

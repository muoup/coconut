from experiment.config import Arm, Stage, Suite
from reasoning.continuation import Prefix
from reasoning.layout import Layout
from tasks.mixture import Mixture
from tasks.musique import MuSiQue
from tasks.openthink import OpenThink
from tasks.traversal import Traversal


task = Mixture({
    "openthink": (OpenThink(full_trace=True, max_hint=96), 8),
    "musique": (MuSiQue(full_trace=True, max_prompt=448, distractors=1), 3),
    "traversal": (Traversal(), 1),
})
layout = Layout(compression=2, max_slots=64)
stages = (
    Stage("written", layout, 100, prefix=Prefix(0, 0, 0), metric="recovery"),
    Stage("early", layout, 100, prefix=Prefix(0.10, 0.35, 6), metric="recovery"),
    Stage("middle", layout, 100, prefix=Prefix(0.30, 0.65, 10), metric="recovery"),
    Stage("late", layout, 100, prefix=Prefix(0.60, 0.90, 14), metric="recovery"),
    Stage("full", layout, 800),
)
learned = Arm("learned", stages, gate_lr=1e-4, max_gate=0.4, latent_grad_clip=1.0,
              stop_weight=0.2, stop_lr=3e-4, rms_features=True)
suite = Suite(task, (learned,), train_size=768, validation_size=96, test_size=480,
              interval=100, patience=12, eval_batch_size=8, benchmark_size=0,
              lora_dropout=0.05, warmup=30,
              validation_controls=("deleted", "shuffled", "oracle", "oracle_shuffled"), max_minutes=180)

from experiment.config import Arm, Stage, Suite
from reasoning.layout import Layout
from tasks.mixture import Mixture
from tasks.musique import MuSiQue
from tasks.openthink import OpenThink
from tasks.traversal import Traversal


task = Mixture({
    "openthink": (OpenThink(), 8),
    "musique": (MuSiQue(max_prompt=448, distractors=1), 3),
    "traversal": (Traversal(), 1),
})
layout = Layout(compression=2, min_slots=1, max_slots=64)
stages = (
    Stage("short", layout, updates=400, max_target_slots=16),
    Stage("mixed", layout, updates=1850),
)
learned = Arm("learned", stages, gate_lr=1e-4, max_gate=0.4, latent_grad_clip=1.0,
              teacher_ce_weight=0.3, kl_weight=0.1, kl_temperature=2.0,
              stop_weight=0.2, stop_lr=3e-4, rms_features=True)
suite = Suite(task, (learned,), train_size=18000, validation_size=96, test_size=480,
              interval=100, patience=46, eval_batch_size=8, benchmark_size=0,
              lora_dropout=0.05, warmup=30,
              validation_controls=("deleted", "shuffled", "oracle", "oracle_shuffled"), max_minutes=180)

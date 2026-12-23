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
stage = Stage("mixed", Layout(4), updates=4500)
learned = Arm("learned", (stage,), gate_lr=1e-4, alignment_weight=1.0)
suite = Suite(task, (learned,), train_size=6000, validation_size=96, test_size=480,
              interval=100, patience=46, eval_batch_size=8, benchmark_size=0,
              validation_controls=("deleted", "shuffled"), max_minutes=180)

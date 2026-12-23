from experiment.config import Arm, Stage, Suite
from reasoning.layout import Layout
from tasks.musique import MuSiQue


smoke = Stage("bridge", Layout(3), updates=128)
learned = Arm("learned", (smoke,), gate_lr=1e-3, alignment_weight=1.0)
suite = Suite(MuSiQue(), (learned,), train_size=1024, validation_size=16, test_size=64,
              interval=20, patience=8, eval_batch_size=8, benchmark_size=0,
              preview_controls=("deleted", "shuffled"))

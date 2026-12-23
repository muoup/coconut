from experiment.config import Arm, Stage, Suite
from reasoning.layout import Layout
from tasks.arithmetic import Arithmetic


stages = tuple(Stage(f"hide-{i}", Layout(i, i), 60, 0.8, "recovery") for i in range(1, 4))
stages += (Stage("full", Layout(4), 60),)

suite = Suite(
    task=Arithmetic(),
    limit=96,
    arms=(
        Arm("explicit", (Stage("explicit", Layout(written_from=0), 90, 0.8),)),
        Arm("raw", stages, parent="explicit"),
        Arm("normalized", stages, parent="explicit", normalize=True),
        Arm("direct", (Stage("direct", Layout(), 90),)),
    ),
)

from experiment.config import Arm, Stage, Suite
from reasoning.layout import Layout
from tasks.traversal import Traversal


def progressive(pause=False):
    return (
        Stage("first", Layout(1, 1, pause), 60, 0.8, "recovery"),
        Stage("second", Layout(2, 2, pause), 60, 0.8, "recovery"),
        Stage("full", Layout(3, pause=pause), 60, 0.8),
        Stage("compress-2", Layout(2, pause=pause), 60, 0.8),
        Stage("compress-1", Layout(1, pause=pause), 60),
    )


written = Layout(written_from=0)
suite = Suite(
    task=Traversal(),
    arms=(
        Arm("warmup", (
            Stage("overfit", written, 30, 0.95, overfit=32),
            Stage("explicit", written, 60, 0.9),
        )),
        Arm("raw", progressive(), parent="warmup"),
        Arm("normalized", progressive(), parent="warmup", normalize=True),
        Arm("pause", progressive(pause=True), parent="warmup"),
        Arm("direct", (Stage("direct", Layout(), 90),)),
        Arm("explicit", (Stage("explicit", written, 90),)),
        Arm("fixed-pause", (Stage("fixed-pause", Layout(3, pause=True), 90),)),
    ),
)

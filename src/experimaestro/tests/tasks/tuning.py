"""A fast objective for the tuning tests"""

from pathlib import Path

from experimaestro import Meta, Param, PathGenerator, Task, field


class Objective(Task):
    """Writes -(x - 0.3)² (fails when x is above ``fail_above``)"""

    x: Param[float]
    fail_above: Param[float] = field(default=2.0, ignore_default=True)
    out: Meta[Path] = field(default_factory=PathGenerator("value.txt"))

    def execute(self):
        if self.x > self.fail_above:
            raise RuntimeError("x is too large")
        self.out.write_text(str(-((self.x - 0.3) ** 2)))


def read_value(task: Objective) -> float:
    return float(task.out.read_text())

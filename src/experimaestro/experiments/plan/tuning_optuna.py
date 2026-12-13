"""Optuna driver for hyperparameter searches (``pip install experimaestro[optuna]``)

.. warning::
    This feature is in **alpha**. The API may change in future releases.
"""

import logging
from typing import Any

import attr

from .tuning import (
    Choice,
    Distribution,
    DriverSetting,
    IntRange,
    LogUniform,
    TuningDriver,
    Uniform,
)

logger = logging.getLogger("xpm.plan.tuning")

#: The samplers (name → class name in optuna.samplers)
SAMPLERS = {
    "tpe": "TPESampler",
    "random": "RandomSampler",
    "cmaes": "CmaEsSampler",
    "gp": "GPSampler",
}


@attr.frozen(kw_only=True)
class Optuna(DriverSetting):
    """Searches with an Optuna sampler, seeded

    :param seed: the sampler's seed
    :param sampler: ``tpe`` (default), ``random``, ``cmaes`` or ``gp``
    :param options: other arguments of the sampler (e.g.
        ``{"n_startup_trials": 5}``)
    """

    seed: int
    sampler: str = "tpe"
    options: tuple[tuple[str, Any], ...] = attr.field(
        default=(), converter=lambda o: tuple(sorted(dict(o).items()))
    )

    def __attrs_post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(
                f"Optuna: unknown sampler {self.sampler!r}"
                f" (one of {', '.join(SAMPLERS)})"
            )

    def key(self) -> str:
        options = "".join(f", {k}={v!r}" for k, v in self.options)
        return f"Optuna(seed={self.seed}, sampler={self.sampler!r}{options})"

    def create(self) -> TuningDriver:
        return _OptunaDriver(self)


class _OptunaDriver(TuningDriver):
    def __init__(self, setting: Optuna):
        try:
            import optuna
        except ImportError as e:
            raise ImportError(
                "the Optuna driver needs optuna: pip install experimaestro[optuna]"
            ) from e
        self.optuna = optuna
        self.setting = setting
        self.space: dict[str, Distribution] = {}
        self.trials: list[Any] = []

    def start(self, space, maximize):
        optuna = self.optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cls = getattr(optuna.samplers, SAMPLERS[self.setting.sampler])
        sampler = cls(seed=self.setting.seed, **dict(self.setting.options))
        self.space = space
        self.study = optuna.create_study(
            direction="maximize" if maximize else "minimize", sampler=sampler
        )

    def _suggest(self, trial) -> dict[str, Any]:
        values = {}
        for path, d in self.space.items():
            match d:
                case Uniform():
                    values[path] = trial.suggest_float(path, d.low, d.high)
                case LogUniform():
                    values[path] = trial.suggest_float(path, d.low, d.high, log=True)
                case IntRange():
                    values[path] = trial.suggest_int(path, d.low, d.high, step=d.step)
                case Choice():
                    index = trial.suggest_categorical(path, list(range(len(d.values))))
                    values[path] = d.values[index]
                case _:
                    raise TypeError(f"Optuna: unsupported distribution {d}")
        return values

    def ask(self, fixed=None):
        trial = self.study.ask()
        values = self._suggest(trial)
        if fixed is not None and values != fixed:
            # Not reproduced (sampler not deterministic, or changed): this
            # trial is dropped, and the recorded values are forced
            self.study.tell(trial, state=self.optuna.trial.TrialState.FAIL)
            params = {
                path: d.encode(fixed[path]) if isinstance(d, Choice) else fixed[path]
                for path, d in self.space.items()
            }
            self.study.enqueue_trial(params)
            trial = self.study.ask()
            values = self._suggest(trial)
        self.trials.append(trial)
        return values

    def tell(self, trial, value):
        if value is None:
            self.study.tell(self.trials[trial], state=self.optuna.trial.TrialState.FAIL)
        else:
            self.study.tell(self.trials[trial], value)

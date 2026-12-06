from experimaestro.experiments.plan import grid

from proj.experiment import p  # type: ignore[import-not-found]
from proj.xps.rates import xp as rates  # type: ignore[import-not-found]

xp = rates.replace(title="Three seeds", plan=rates.plan * grid(p.seed, [1, 2, 3]))

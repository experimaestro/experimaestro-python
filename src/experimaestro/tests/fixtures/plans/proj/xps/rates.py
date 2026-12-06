from experimaestro.experiments.plan import ExperimentDef, grid

from proj.experiment import p, run  # type: ignore[import-not-found]

xp = ExperimentDef(experiment=run, plan=grid(p.lr, [0.1, 0.01]))

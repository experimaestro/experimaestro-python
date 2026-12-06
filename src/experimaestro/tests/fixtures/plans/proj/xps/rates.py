from experimaestro.experiments.plan import ExperimentDefinition, grid

from proj.experiment import p, run  # type: ignore[import-not-found]

xp = ExperimentDefinition(experiment=run, plan=grid(p.lr, [0.1, 0.01]))

"""A YAML grid search expanded by generate_grid (deprecated, test_plan_cli)"""

from experimaestro.experiments import generate_grid

from plans_fixture import Spec  # type: ignore[import-not-found]


def run(helper, spec: Spec):
    for config, tags in generate_grid(spec):
        print(f"GRID {tags}")  # noqa: T201

# Feature stability

Most of experimaestro is stable. Newer features are marked **alpha** or
**beta** in the documentation (a warning box at the top of their page or
section, or "(beta)" in a heading) and in their docstrings.

| Level | What it means | What can change | Use it for |
|-------|---------------|-----------------|------------|
| **Alpha** | Incomplete or not reliable yet: parts are missing, or the results can be wrong in some setups | Anything, without a deprecation period; the feature can also be removed | Trying it and giving feedback, not experiments you depend on |
| **Beta** | Complete and tested, used in real experiments | The Python API, the YAML keys and the files written on disk can still change in a minor release; the change is announced in the changelog, with a deprecation warning when possible | Real experiments, as long as you read the changelog when upgrading |
| **Stable** | Everything not marked alpha or beta | Changes go through a deprecation period (a warning first, removal in a later release); task identifiers are kept stable | Everything |

## Current alpha and beta features

| Feature | Level | Since | Notes |
|---------|-------|-------|-------|
| [Carbon tracking on Apple Silicon](experiments/carbon.md#apple-silicon) | Alpha | 2.0 | The counters cover the whole chip, and macOS 27 freezes most of them |
| [Patches and plans](experiments/plans.md) | Alpha | 3.0 | The recommended way to declare sweeps despite the alpha status: changes will keep backward compatibility as much as possible, or come with upgrade tools. Grid search in YAML files still works, and will be deprecated once plans are beta |
| [Experiment actions](experiments/actions.md) | Beta | 2.3 (alpha) | |
| [Auxiliary workspace folders](settings.md#auxiliary-folders-beta) (`backup`, `move`, `use`) | Beta | 2.4 | Replace `alt_workspaces` (removed in 3.0); a warning is logged when they are used |
| [SLURM pilot allocations](launchers/index.md#pilot-allocations-beta) | Beta | 2.9 | |

A feature leaves alpha when it is complete and reliable, and leaves beta when
its API and on-disk formats have not needed to change for a while; the
changelog says when.

## Not supported

The [SSH connector](connectors/index.md#connectors), meant to run the tasks
of an experiment on another machine through SSH, does not work and is not
maintained. [Remote workspaces](connectors/index.md#remote-workspaces),
which follow and manage a cluster's experiments from your laptop over SSH,
are stable.

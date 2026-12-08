"""The ``remote.yaml`` file (see :mod:`.project`)

Apart from :mod:`.project`, so that pydantic is only loaded when it is read.
"""

from pydantic import BaseModel, ConfigDict, Field


class SyncConfiguration(BaseModel):
    """What is sent to the remote host"""

    model_config = ConfigDict(extra="forbid")

    exclude: list[str] = Field(default_factory=list)
    """Files not to send (rsync patterns)"""

    include: list[str] = Field(default_factory=list)
    """Files to send even if excluded or ignored by git (rsync patterns)"""

    delete: bool = False
    """Delete the remote files that do not exist locally (except the excluded
    ones)"""

    options: list[str] | None = None
    """rsync options replacing the default ones, including the default
    exclusions (``DEFAULT_EXCLUDES`` and the files ignored by git)"""

    extra: list[str] = Field(default_factory=list)
    """Additional rsync options (given first: their filters take precedence)"""


class RemoteConfiguration(BaseModel):
    """A remote of ``remote.yaml``"""

    model_config = ConfigDict(extra="forbid")

    folder: str
    """The project folder on the remote host (relative to the home)"""

    host: str | None = None
    """SSH host"""

    workdir: str | None = None
    """Path of the workspace on the remote host"""

    workspace: str | None = None
    """A remote workspace of ``settings.yaml``, giving the default value of the
    host, workdir, shell_init and options"""

    command: str = "uv run experimaestro"
    """The command running experimaestro in the remote folder"""

    shell_init: str | None = None
    """Shell commands to run first"""

    options: list[str] | None = None
    """Additional SSH options"""

    output: str = "run"
    """Folder of the outputs of the experiments"""

    run_args: list[str] = Field(default_factory=list)
    """Arguments added to ``experimaestro run``"""

    sync: SyncConfiguration = Field(default_factory=SyncConfiguration)

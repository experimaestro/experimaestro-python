# Configuration registers

__lazy_modules__ = ["yaml", "pydantic"]  # PEP 810 (Python 3.15+)

from contextlib import contextmanager
from typing import ClassVar, Optional

from pathlib import Path
import typing
import yaml
from pydantic import TypeAdapter
from importlib.metadata import entry_points
from experimaestro.utils import logger
from .base import ConnectorConfiguration, TokenConfiguration
from .specs import HostRequirement, RequirementUnion

if typing.TYPE_CHECKING:
    from experimaestro.launchers import Launcher
    from experimaestro.tokens import Token


class LauncherNotFoundError(Exception):
    pass


Connectors = dict[str, dict[str, ConnectorConfiguration]]
Tokens = dict[str, dict[str, TokenConfiguration]]


def load_yaml(schema_map: dict[str, type], path: Path):
    if not path.is_file():
        return {}

    logger.debug("Loading %s", path)
    with path.open("rt") as fp:
        cfg = yaml.safe_load(fp)

    result = {}
    for key, value in cfg.items():
        if key in schema_map:
            adapter = TypeAdapter(schema_map[key])
            result[key] = adapter.validate_python(value)
        else:
            result[key] = value
    return result


@contextmanager
def ensure_enter(fp):
    """Behaves as a resource, whether it is one or not"""
    if hasattr(fp, "__enter__"):
        with fp as _fp:
            yield _fp
    else:
        yield fp


class LauncherRegistry:
    INSTANCES: ClassVar[dict[Path, "LauncherRegistry"]] = {}
    CURRENT_CONFIG_DIR: ClassVar[Path | None] = None

    @staticmethod
    def instance():
        """Returns an instance for the current configuration directory"""
        if LauncherRegistry.CURRENT_CONFIG_DIR is None:
            LauncherRegistry.CURRENT_CONFIG_DIR = Path(
                "~/.config/experimaestro"
            ).expanduser()

        if LauncherRegistry.CURRENT_CONFIG_DIR not in LauncherRegistry.INSTANCES:
            LauncherRegistry.INSTANCES[LauncherRegistry.CURRENT_CONFIG_DIR] = (
                LauncherRegistry(LauncherRegistry.CURRENT_CONFIG_DIR)
            )

        return LauncherRegistry.INSTANCES[LauncherRegistry.CURRENT_CONFIG_DIR]

    @staticmethod
    def set_config_dir(config_dir: Path):
        LauncherRegistry.CURRENT_CONFIG_DIR = config_dir

    def __init__(self, basepath: Path):
        self.basepath = basepath
        self.launchers_py = basepath / "launchers.py"
        self.connectors_schema: dict[str, type] = {}
        self.tokens_schema: dict[str, type] = {}
        self.find_launcher_fn = None

        # Use entry points for connectors and launchers
        for entry_point in entry_points(group="experimaestro.connectors"):
            entry_point.load().init_registry(self)

        for entry_point in entry_points(group="experimaestro.tokens"):
            entry_point.load().init_registry(self)

        # Register the find launcher function if it exists
        if self.launchers_py.is_file():
            logger.info("Loading %s", self.launchers_py)

            from importlib import util

            with ensure_enter(self.launchers_py.__fspath__()) as fp:
                spec = util.spec_from_file_location("xpm_launchers_conf", fp)
                module = util.module_from_spec(spec)
                spec.loader.exec_module(module)

            self.find_launcher_fn = getattr(module, "find_launcher", None)
            if self.find_launcher_fn is None:
                logger.warning(
                    "No find_launcher() function was found in %s", self.launchers_py
                )

        # Read the configuration file
        self.connectors = load_yaml(
            self.connectors_schema, basepath / "connectors.yaml"
        )
        self.tokens = load_yaml(self.tokens_schema, basepath / "tokens.yaml")

    def register_connector(self, identifier: str, cls: type):
        self.connectors_schema[identifier] = cls

    def register_token(self, identifier: str, cls: type):
        self.tokens_schema[identifier] = cls

    def getToken(self, identifier: str) -> "Token":
        for tokens in self.tokens.values():
            if identifier in tokens:
                return tokens[identifier].create(self, identifier)
        raise AssertionError(f"No token with identifier {identifier}")

    def getConnector(self, identifier: str):
        for connectors in self.connectors.values():
            if identifier in connectors:
                return connectors[identifier].create(self)

        # Default local connector
        if identifier == "local":
            from experimaestro.connectors.local import LocalConnector

            return LocalConnector.instance()

        raise AssertionError(f"No connector with identifier {identifier}")

    def find(
        self, *input_specs: HostRequirement | str, tags: set[str] = set()
    ) -> Optional["Launcher"]:
        """ "
        Arguments:
            spec: The processing requirements
            tags: Restrict the launchers to those containing one of the specified tags
        """

        if self.find_launcher_fn is None:
            logger.warning(
                "No launcher configuration found at %s: falling back to local DirectLauncher.\n"
                "Tip: To configure launchers with resource management:\n"
                "  - Local machine / laptop: experimaestro launchers direct generate -y\n"
                "  - SLURM cluster:          experimaestro launchers slurm generate -y\n"
                "  - Documentation:          https://experimaestro-python.readthedocs.io/en/latest/launchers/index.html",
                self.launchers_py,
            )
            from experimaestro.launchers.direct import DirectLauncher
            from experimaestro.connectors.local import LocalConnector

            return DirectLauncher(LocalConnector.instance())

        # Parse specs
        from .parser import parse

        specs = RequirementUnion()
        for spec in input_specs:
            if isinstance(spec, str):
                specs.add(parse(spec))
            else:
                specs.add(spec)

        # Use launcher function
        from experimaestro.launchers import Launcher

        if self.find_launcher_fn is not None:
            for spec in specs.requirements:
                if found := self.find_launcher_fn(spec, tags):
                    # One launcher, or several ones by order of preference:
                    # the first one is used, the others are its fallbacks
                    launchers = (
                        list(found) if isinstance(found, (list, tuple)) else [found]
                    )
                    for launcher in launchers:
                        assert isinstance(launcher, Launcher), (
                            f"{self.find_launcher_fn} did not return a Launcher "
                            f"(or a list of launchers) but {type(launcher)}"
                        )
                    launcher, *fallbacks = launchers
                    if fallbacks:
                        launcher.fallbacks = fallbacks
                    return launcher

        return None


def find_launcher(*specs: HostRequirement | str, tags: set[str] = set()) -> "Launcher":
    """Find a launcher matching a given specification"""
    registry = LauncherRegistry.instance()
    launcher = registry.find(*specs, tags=tags)
    if not launcher:
        specs_str = ", ".join(str(s) for s in specs)
        tags_info = f" (tags={tags})" if tags else ""
        sample_spec = str(specs[0]) if specs else "cpu(cores=2)"
        raise LauncherNotFoundError(
            f"No launcher matched specification: {specs_str}{tags_info} "
            f"(using {registry.launchers_py}).\n"
            "How to fix:\n"
            "  1. Adjust the requested resources or add a fallback with '|' "
            "(e.g. 'gpu(mem=4G) | cpu(cores=2)') if they exceed your host capabilities.\n"
            f"  2. Regenerate or edit {registry.launchers_py}:\n"
            "     - Local machine / laptop: experimaestro launchers direct generate -y\n"
            "     - SLURM cluster:          experimaestro launchers slurm generate -y\n"
            f'  3. Test your specification with: experimaestro tools find-launchers "{sample_spec}"\n'
            "  4. Documentation: https://experimaestro-python.readthedocs.io/en/latest/launchers/index.html"
        )
    return launcher

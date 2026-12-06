from collections.abc import Callable
import uuid
import ipywidgets as widgets
from experimaestro import experiment
from experimaestro.settings import ServerSettings
from IPython.display import display
from .jobs import jobmonitor  # noqa: F401


class serverwidget:
    """Starts an experiment and its web interface, with a stop/start button

    :param name: the workspace folder, also used as the experiment ID
    :param port: the port of the web interface
    :param hook: called with the widget each time the experiment starts
        (``widget.current`` is the experiment)
    :param environment: environment variables set for the tasks
    """

    TOKEN = uuid.uuid4().hex

    def __init__(
        self,
        name,
        *,
        port=12345,
        hook: Callable[["serverwidget"], None] | None = None,
        environment: dict[str, str] | None = None,
    ):
        self.name = name

        self.environment = environment or {}
        self.hook = hook
        self.port = port
        self.button = widgets.Button(description="Start the experimaestro server")
        self.output = widgets.Output()
        display(self.button, self.output)
        self.button.on_click(self.on_button_clicked)

        self.on_button_clicked(True)
        self.refresh()

    def refresh(self):
        self.output.clear_output()
        with self.output:
            if experiment.CURRENT:
                self.button.description = "Stop experimaestro server"
                print(  # noqa: T201
                    f"Server started : http://localhost:{self.port}/auth?xpm-token={serverwidget.TOKEN}"
                )
            else:
                self.button.description = "Start experimaestro server"
                print("Server stopped")  # noqa: T201

    def on_button_clicked(self, b):
        with self.output:
            if experiment.CURRENT:
                try:
                    experiment.CURRENT.__exit__(None, None, None)
                except Exception:
                    print("Error while stopping experimaestro")  # noqa: T201
                self.current = experiment.CURRENT
            else:
                self.current = experiment(self.name, self.name).__enter__()
                self.current.scheduler.start_server(
                    ServerSettings(
                        host="localhost", port=self.port, token=serverwidget.TOKEN
                    )
                )
                for key, value in self.environment.items():
                    self.current.setenv(key, value)
                if self.hook:
                    self.hook(self)

        self.refresh()

"""FastAPI application factory (pure DI; no concrete construction).

The composition root for the serving layer is ``scripts/serve.py`` --
NOT ``orchestration/wiring.py``: the import-linter layer contract puts
``serving`` ABOVE ``orchestration``, so wiring cannot import serving
(a deliberate, documented deviation from the plan's earlier D-G
sketch; recorded in docs/plans/2026-07-02-faz11-12-serving-plan.md).
``create_app`` receives every collaborator ready-built.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from evolutionai.serving.broadcaster import Broadcaster
from evolutionai.serving.commands import CommandBus
from evolutionai.serving.routes import train as train_routes
from evolutionai.serving.tasks import TaskManager

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    *,
    task_manager: TaskManager,
    command_bus: CommandBus,
    broadcaster: Broadcaster,
    runs_root: Path,
) -> FastAPI:
    app = FastAPI(title="EvolutionAI", docs_url=None, redoc_url=None)

    train_routes.register_routes(
        app,
        task_manager=task_manager,
        command_bus=command_bus,
        broadcaster=broadcaster,
        runs_root=runs_root,
    )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )
    return app

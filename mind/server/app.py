"""FastAPI factory — slim, only wires routes and static files.

Per master plan §11 modularity rules: this file stays under 200 lines.
Endpoint logic lives in `mind.server.routes.*` modules.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mind.server.routes.verify import router as verify_router
from mind.server.routes.v0 import router as v0_router
from mind.server.routes.tokenizer import router as tokenizer_router
from mind.server.routes.data import router as data_router
from mind.server.routes.train import router as train_router
from mind.server.routes.arena import router as arena_router
from mind.server.routes.signals import router as signals_router
from mind.server import warmup


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(
        title="EvolutionAI Control Plane",
        description="Web UI to drive every phase of the EvolutionAI project from the browser.",
        version="0.0.1",
    )

    app.include_router(verify_router, prefix="/api/verify", tags=["verify"])
    app.include_router(v0_router, prefix="/api/v0", tags=["v0"])
    app.include_router(tokenizer_router, prefix="/api/tokenizer", tags=["tokenizer"])
    app.include_router(data_router, prefix="/api/data", tags=["data"])
    app.include_router(train_router, prefix="/api/train", tags=["train"])
    app.include_router(arena_router, prefix="/api/arena", tags=["arena"])
    app.include_router(signals_router, prefix="/api/signals", tags=["signals"])

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/warmup")
    def get_warmup() -> dict:
        """Expose warmup state so the UI can show dataset-cache status."""
        return warmup.warmup_state()

    @app.on_event("startup")
    def _start_warmup() -> None:
        # Prefetch HF dataset metadata + first shard + tokenizer in background.
        # This makes the first "Veri Hazırla" click feel instant if the user
        # waits a minute after server boot.
        warmup.kick_off()

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()

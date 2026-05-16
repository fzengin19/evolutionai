"""FastAPI factory: routes, static files, and shared websocket events."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mind.runtime_env import configure_torch_runtime

configure_torch_runtime()

from mind.server.routes.verify import router as verify_router
from mind.server.routes.v0 import router as v0_router
from mind.server.routes.tokenizer import router as tokenizer_router
from mind.server.routes.data import router as data_router
from mind.server.routes.train import router as train_router
from mind.server.routes.arena import router as arena_router
from mind.server.routes.signals import router as signals_router
from mind.server.routes.chat import router as chat_router
from mind.server import warmup
from mind.server import broadcaster


STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    warmup.kick_off()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="EvolutionAI Control Plane",
        description="Web UI for training, evolution telemetry, replay, and inference.",
        lifespan=lifespan,
    )

    app.include_router(verify_router, prefix="/api/verify", tags=["verify"])
    app.include_router(v0_router, prefix="/api/v0", tags=["v0"])
    app.include_router(tokenizer_router, prefix="/api/tokenizer", tags=["tokenizer"])
    app.include_router(data_router, prefix="/api/data", tags=["data"])
    app.include_router(train_router, prefix="/api/train", tags=["train"])
    app.include_router(arena_router, prefix="/api/arena", tags=["arena"])
    app.include_router(signals_router, prefix="/api/signals", tags=["signals"])
    app.include_router(chat_router, prefix="/api/inference", tags=["inference"])

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/warmup")
    def get_warmup() -> dict:
        """Expose warmup state so the UI can show dataset-cache status."""
        return warmup.warmup_state()

    @app.websocket("/ws")
    async def websocket_events(ws: WebSocket) -> None:
        await broadcaster.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            broadcaster.disconnect(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()

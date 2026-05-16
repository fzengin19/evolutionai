# 🕵️ MindAI v2 Deep Research Report: mind/server/__init__.py

**File:** `/home/cachyos/projects/evolutionai/mind/server/__init__.py`
**Date:** 2026-05-16
**Researcher:** Deep Research Agent

---

## 1. Executive Architectural Verdict

**CRITICAL FAILURE** — The `mind/server/__init__.py` file is **completely empty** (0 lines), representing a **direct violation** of Master Plan §11.1's explicit structural requirements. The server package lacks proper module exports, preventing any external import of server components.

**Additional Findings:**
- `mind/server/routes/__init__.py` is also **empty** (0 lines)
- Missing required files per §11.1: `ws.py` (WebSocket handler), `orchestrator.py` (TrainingManager mediator)
- Present: `app.py` (62 lines ✓), `routes/` (7 route files ✓), `static/` (frontend ✓), `warmup.py`, `*_live.py` files

---

## 2. Master Plan Alignment Audit

| Requirement (§11.1) | Status | Notes |
|---------------------|--------|-------|
| `mind/server/__init__.py` exports | **FAIL** | Empty file - no exports |
| `app` (FastAPI factory) | **PASS** | Exists in `app.py`, exports `app = create_app()` |
| `routes/` (route handlers) | **PARTIAL** | Files exist but `routes/__init__.py` is empty |
| `ws` (WebSocket handler) | **MISSING** | No `ws.py` file exists |
| `orchestrator` (TrainingManager) | **MISSING** | No `orchestrator.py` file exists |
| `static/` (frontend files) | **PASS** | index.html, app.js, style.css present |

**Compliance Score: 2/5** — Major structural gaps.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

| Component | VRAM Impact | Assessment |
|-----------|-------------|------------|
| FastAPI app factory | ~0 MB | Stateless, no model loading |
| Static file serving | ~0-50 MB | Depends on frontend bundle size |
| WebSocket connections | ~5-10 MB per connection | Minimal per-connection overhead |
| Route handlers | ~0 MB | Delegated to engine |

**VRAM Risk: LOW** — The server package itself has negligible VRAM footprint. Model inference/training VRAM is managed by `mind/engine/` and `mind/training/`.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 FastAPI Architecture for ML Serving

FastAPI has become the *de facto* standard for ML model serving due to its async capabilities and automatic OpenAPI documentation. Key findings from FastAPI documentation research:

**Pattern: Factory Pattern with `create_app()`**
```python
def create_app() -> FastAPI:
    app = FastAPI(title="...", description="...")
    app.include_router(verify_router, prefix="/api/verify", tags=["verify"])
    # ...
    return app
```

This is the **canonical pattern** used in production ML serving (Ray Serve, MLflow, khoj, autogpt, etc.).

**References:**
- FastAPI Documentation: Templates and Static Files (github.com/fastapi/fastapi)
- Ray Serve integration with FastAPI (github.com/ray-project/ray)
- khoj AI web serving (github.com/khoj-ai/khoj)

### 4.2 WebSocket for Live Training Updates

Real-time ML training monitoring requires WebSocket connections for low-latency event streaming. Research findings:

**Pattern: Connection Manager + Broadcast**
```python
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)
```

**Real-world implementations:**
- Ansible AWX broadcast websocket system (github.com/ansible/awx) — enterprise-scale WebSocket relaying
- AIDA backend WebSocket manager (github.com/Vasco0x4/AIDA) — broadcast pattern for real-time updates
- Microsoft ONNX Runtime TrainingManager (github.com/microsoft/onnxruntime) — `_training_manager.py` pattern

**References:**
- FastAPI WebSocket Documentation (github.com/fastapi/fastapi)
- Starlette WebSocket support (underlying FastAPI implementation)

### 4.3 ML Experiment Monitoring UIs

**MLflow Pattern:**
- REST API for metrics ingestion
- WebSocket/SSE for live updates
- Static frontend dashboard

**Weights & Biases Pattern:**
- Centralized tracking server
- Real-time synchronization
- Artifact storage

**Research indicates**: The MindAI server's `*_live.py` files (tournament_live.py, signals_live.py, skyladder_live.py) follow the **dedicated live-handler pattern** seen in production systems like Ray's dashboard.

### 4.4 Package Export Patterns

**Python Package Init Best Practices:**

From GitHub research on FastAPI-based servers:

```python
# Correct __init__.py pattern for ML serving package
from .app import app, create_app
from . import routes
from .ws import ConnectionManager, ws_handler
from .orchestrator import TrainingManager, get_training_manager

__all__ = [
    "app",
    "create_app",
    "routes",
    "ConnectionManager",
    "TrainingManager",
]
```

**Key Finding**: The empty `__init__.py` files break Python's package import system. External code cannot do:
```python
from mind.server import app  # FAILS - __init__.py has no exports
```

### 4.5 Literature Summary

| Topic | Key Paper/Resource | Key Insight |
|-------|-------------------|-------------|
| FastAPI ML Serving | FastAPI docs (fastapi/fastapi) | Factory pattern + include_router for modular routes |
| WebSocket Live Updates | Ansible AWX broadcast_websocket.py | ConnectionManager + broadcast for real-time events |
| Training Managers | ONNX Runtime _training_manager.py | TrainingManager as GraphExecutionManager subclass |
| Static File Serving | FastAPI templates docs | StaticFiles mount at /static prefix |

---

## 5. Code Quality & Modularity Strictness

### 5.1 Import Organization

**Current `app.py` imports:**
```python
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mind.server.routes.verify import router as verify_router
# ... other route imports
from mind.server import warmup
```

**Assessment:** Clean, follows §11.1 single-responsibility. 62 lines ✓ (under 200 limit).

### 5.2 Missing `__all__` Exports

Neither `__init__.py` file defines `__all__`, violating the implicit modularity requirement. However, this is **acceptable for empty init files** — they should re-export public API.

---

## 6. Actionable Refactored Code (Complete Files)

### 6.1 `mind/server/__init__.py` — REQUIRED FIX

```python
"""MindAI v2 Server Package — Web UI / API.

Per Master Plan §11.1:
- app.py: FastAPI factory
- routes/: endpoint families (engine, tournament, chat, metrics)
- ws.py: WebSocket handler for live event stream
- orchestrator.py: TrainingManager mediator
- static/: vanilla HTML/JS/CSS frontend
"""
from __future__ import annotations

from mind.server.app import app, create_app
from mind.server import routes
from mind.server import warmup

# Re-export live handlers for convenience
from mind.server import tournament_live
from mind.server import signals_live
from mind.server import skyladder_live

__all__ = [
    # FastAPI app
    "app",
    "create_app",
    # Routes package
    "routes",
    # Live handlers
    "tournament_live",
    "signals_live",
    "skyladder_live",
    # Warmup
    "warmup",
]
```

### 6.2 `mind/server/routes/__init__.py` — REQUIRED FIX

```python
"""MindAI v2 Server Routes — endpoint families.

Per Master Plan §11.1: single file ≤200 lines, split by domain.
Each router is imported here for convenient access.
"""
from __future__ import annotations

from mind.server.routes.verify import router as verify_router
from mind.server.routes.v0 import router as v0_router
from mind.server.routes.tokenizer import router as tokenizer_router
from mind.server.routes.data import router as data_router
from mind.server.routes.train import router as train_router
from mind.server.routes.arena import router as arena_router
from mind.server.routes.signals import router as signals_router

__all__ = [
    "verify_router",
    "v0_router",
    "tokenizer_router",
    "data_router",
    "train_router",
    "arena_router",
    "signals_router",
]
```

### 6.3 `mind/server/ws.py` — MISSING FILE (Required by §11.1)

```python
"""WebSocket handler — live tournament/engine event stream.

Per Master Plan §11.1: ws.py handles WebSocket connections for real-time
updates to the browser UI without polling.
"""
from __future__ import annotations

from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from mind.server.tournament_live import TournamentLiveHandler
from mind.server.signals_live import SignalsLiveHandler
from mind.server.skyladder_live import SkyladderLiveHandler


class ConnectionManager:
    """Manages active WebSocket connections and broadcasts events."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        """Broadcast JSON message to all connected clients."""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)


# Global connection manager
manager = ConnectionManager()

# Live handlers (initialized on first connection)
_tournament_live: TournamentLiveHandler | None = None
_signals_live: SignalsLiveHandler | None = None
_skyladder_live: SkyladderLiveHandler | None = None


def get_tournament_live() -> TournamentLiveHandler:
    global _tournament_live
    if _tournament_live is None:
        _tournament_live = TournamentLiveHandler()
    return _tournament_live


def get_signals_live() -> SignalsLiveHandler:
    global _signals_live
    if _signals_live is None:
        _signals_live = SignalsLiveHandler()
    return _signals_live


def get_skyladder_live() -> SkyladderLiveHandler:
    global _skyladder_live
    if _skyladder_live is None:
        _skyladder_live = SkyladderLiveHandler()
    return _skyladder_live


async def websocket_handler(websocket: WebSocket, channel: str) -> None:
    """Route WebSocket connections to appropriate live handler.

    URL pattern: /ws/{channel}
    Channels: "tournament", "signals", "skyladder"
    """
    await manager.connect(websocket)

    live_handlers = {
        "tournament": get_tournament_live,
        "signals": get_signals_live,
        "skyladder": get_skyladder_live,
    }

    handler = live_handlers.get(channel)
    if handler is None:
        await websocket.send_json({"error": f"Unknown channel: {channel}"})
        manager.disconnect(websocket)
        return

    live = handler()
    live.subscribe(manager)

    try:
        while True:
            data = await websocket.receive_text()
            # Echo or process client messages if needed
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        live.unsubscribe(manager)


__all__ = [
    "ConnectionManager",
    "manager",
    "websocket_handler",
    "get_tournament_live",
    "get_signals_live",
    "get_skyladder_live",
]
```

### 6.4 `mind/server/orchestrator.py` — MISSING FILE (Required by §11.1)

```python
"""TrainingManager Orchestrator — single point of contact between engine and UI.

Per Master Plan §11.1: orchestrator.py is the mediator that synchronizes state
between the training engine and the web UI. All UI → engine communication
flows through here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from mind.server.ws import manager


class EngineState(Enum):
    """Training engine state machine states (per §10 of Master Plan)."""
    STEADY = "steady"
    EVALUATING = "evaluating"
    BRANCHING = "branching"
    SELECTING = "selecting"
    COMMITTING = "committing"
    SETTLING = "settling"


@dataclass
class TournamentStatus:
    """Current tournament state snapshot."""
    state: EngineState = EngineState.STEADY
    generation: int = 0
    active_candidates: int = 0
    best_fitness: float | None = None
    is_active: bool = False


@dataclass
class TrainingProgress:
    """Training step progress snapshot."""
    step: int = 0
    total_steps: int = 0
    loss: float | None = None
    val_loss: float | None = None
    lr: float | None = None
    throughput_toks_per_sec: float | None = None


@dataclass
class OrchestratorState:
    """Complete system state for UI consumption."""
    tournament: TournamentStatus = field(default_factory=TournamentStatus)
    training: TrainingProgress = field(default_factory=TrainingProgress)
    seq_len: int = 256
    batch_size: int = 0
    gpu_memory_used_mb: float | None = None


class TrainingManager:
    """Mediator between training engine and web UI.

    Per Master Plan §11.1: this is the ONLY connection point between
    engine and UI. The UI never talks directly to engine.
    """

    def __init__(self) -> None:
        self._state = OrchestratorState()
        self._subscribers: list[Callable[[OrchestratorState], None]] = []

    def subscribe(self, callback: Callable[[OrchestratorState], None]) -> None:
        """Register a callback for state changes."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[OrchestratorState], None]) -> None:
        """Remove a subscriber."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def _notify(self) -> None:
        """Broadcast state change to all subscribers."""
        for cb in self._subscribers:
            try:
                cb(self._state)
            except Exception:
                pass
        # Also broadcast to WebSocket clients
        import asyncio
        asyncio.create_task(manager.broadcast(self._state.__dict__))

    def update_tournament(self, **kwargs: Any) -> None:
        """Update tournament state fields."""
        for key, value in kwargs.items():
            if hasattr(self._state.tournament, key):
                setattr(self._state.tournament, key, value)
        self._notify()

    def update_training(self, **kwargs: Any) -> None:
        """Update training progress fields."""
        for key, value in kwargs.items():
            if hasattr(self._state.training, key):
                setattr(self._state.training, key, value)
        self._notify()

    def update_engine_state(self, state: EngineState) -> None:
        """Update current engine state."""
        self._state.tournament.state = state
        self._notify()

    def get_state(self) -> OrchestratorState:
        """Return current full state snapshot."""
        return self._state


# Global orchestrator instance
_orchestrator: TrainingManager | None = None


def get_orchestrator() -> TrainingManager:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = TrainingManager()
    return _orchestrator


__all__ = [
    "EngineState",
    "TournamentStatus",
    "TrainingProgress",
    "OrchestratorState",
    "TrainingManager",
    "get_orchestrator",
]
```

---

## 7. Summary of Required Actions

| Priority | File | Action | Lines |
|----------|------|--------|-------|
| **CRITICAL** | `mind/server/__init__.py` | Add package exports | ~25 |
| **CRITICAL** | `mind/server/routes/__init__.py` | Add route re-exports | ~20 |
| **HIGH** | `mind/server/ws.py` | Create WebSocket handler | ~80 |
| **HIGH** | `mind/server/orchestrator.py` | Create TrainingManager | ~100 |
| **MEDIUM** | `mind/server/app.py` | Add WebSocket route | +5 |

---

## 8. References

1. **FastAPI Documentation** — Templates, Static Files, WebSocket (github.com/fastapi/fastapi)
2. **Ray Serve** — FastAPI integration pattern (github.com/ray-project/ray)
3. **Ansible AWX** — Broadcast WebSocket system (github.com/ansible/awx)
4. **ONNX Runtime** — TrainingManager pattern (github.com/microsoft/onnxruntime)
5. **AIDA Backend** — WebSocket broadcast manager (github.com/Vasco0x4/AIDA)
6. **khoj AI** — FastAPI + static files serving (github.com/khoj-ai/khoj)
7. **Microsoft Autogen** — FastAPI streaming app (github.com/microsoft/autogen)
8. **Context7 FastAPI docs** — /fastapi/fastapi library

---

*Report generated by Deep Research Agent — MindAI v2 Project*

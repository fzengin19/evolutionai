"""Launch the EvolutionAI control-plane web server.

Loads .env, adds /opt/rocm/bin to PATH so subprocess calls to rocminfo / rocm-smi
work, then starts uvicorn against `mind.server.app:app`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _ensure_rocm_on_path() -> None:
    rocm_bin = "/opt/rocm/bin"
    if Path(rocm_bin).is_dir() and rocm_bin not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = rocm_bin + ":" + os.environ.get("PATH", "")


def main() -> int:
    _load_dotenv()
    _ensure_rocm_on_path()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import uvicorn

    host = os.environ.get("EVOL_SERVE_HOST", "127.0.0.1")
    port = int(os.environ.get("EVOL_SERVE_PORT", "8000"))
    reload_flag = os.environ.get("EVOL_SERVE_RELOAD", "0") == "1"

    print(f"[serve] starting on http://{host}:{port}  (reload={reload_flag})")
    uvicorn.run(
        "mind.server.app:app",
        host=host,
        port=port,
        reload=reload_flag,
        log_level=os.environ.get("EVOL_LOG_LEVEL", "info").lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Start everything without Docker Compose: python -m scripts.dev [--fresh | --public]   then open http://127.0.0.1:8000

GigSim, three MCP servers over HTTP, the worker and the API (which serves the built web app). Ctrl+C stops all.
--fresh   uses a new empty data folder instead of ./var.
--public  for a single-container host such as Railway: listens on all addresses, refuses to start without real
          secrets, keeps the helper servers private and restarts them if they stop.
"""
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time

PY = sys.executable
PORT = os.environ.get("PORT", "8000")


def public_env(env: dict) -> dict:
    """The demo password and development keys are in the public repository, so a public site must never use them."""
    missing = [k for k in ("APP_SECRET_KEY", "REVIEWER_PASSWORD") if env.get(k, "") in ("", "replace_me", "gigbid-demo")]
    if missing:
        raise SystemExit(f"--public needs these environment variables: {', '.join(missing)}")
    if len(env["APP_SECRET_KEY"]) < 32:
        raise SystemExit("APP_SECRET_KEY must have at least 32 characters")
    internal = {k: env.get(k) or secrets.token_hex(24) for k in ("MCP_SERVICE_TOKEN", "GIGSIM_API_TOKEN")}
    return {**env, **internal, "APP_ENV": "production", "MCP_HOST": "127.0.0.1", "EMBED_THREADS": env.get("EMBED_THREADS", "2")}


def main() -> None:
    public = "--public" in sys.argv
    env = {**os.environ, "MCP_TRANSPORT": "http", "PYTHONUNBUFFERED": "1"}
    if public:
        env = public_env(env)
    if "--fresh" in sys.argv:
        d = tempfile.mkdtemp(prefix="gigbid-")
        env |= {"GIGBID_VAR": d, "GIGSIM_DB": f"{d}/gigsim.db", "AUDIT_LOG": f"{d}/audit.jsonl", "WORKSPACE_DB": f"{d}/workspace.db"}
    cmds = [[PY, "-m", "uvicorn", "gigsim.app:make", "--factory", "--port", "8081", "--log-level", "warning"],
            *[[PY, "-m", f"mcp_servers.{s}.server", "--http"] for s in ("marketplace", "portfolio", "workspace")],
            [PY, "-m", "uvicorn", "apps.api.main:app", "--host", "0.0.0.0" if public else "127.0.0.1", "--port", PORT, "--log-level", "warning"],
            [PY, "-m", "worker.main"]]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how a container is asked to stop
    procs: list[subprocess.Popen] = []

    def start(c: list[str]) -> subprocess.Popen:
        p = subprocess.Popen(c, env=env)
        print("started", " ".join(c[2:5]), "pid", p.pid, flush=True)
        return p

    try:
        for c in cmds:
            procs.append(start(c))
        while all(p.poll() is None for p in procs[-2:]):  # the API and the worker may not die
            for i, p in enumerate(procs[:-2]):  # locally a dead MCP server stays dead: that is the degraded-mode demo
                if public and p.poll() is not None:
                    procs[i] = start(cmds[i])
            time.sleep(1)
        sys.exit(1)  # tells the host to restart the container
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()

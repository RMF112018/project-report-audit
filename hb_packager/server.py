from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Tuple


def _find_repo_root(start: Path) -> Path:
    cur = start
    for _ in range(5):  # don't traverse too far
        if (cur / "pyproject.toml").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return start


def _read_version() -> str:
    try:
        # Prefer package version
        from . import __version__  # type: ignore

        if __version__:
            return str(__version__)
    except Exception:
        pass

    # Fallback: attempt to read from pyproject.toml using tomllib (3.11+) if available
    try:
        import tomllib  # type: ignore[attr-defined]

        repo_root = _find_repo_root(Path(__file__).resolve().parents[1])
        pp = repo_root / "pyproject.toml"
        if pp.exists():
            data = tomllib.loads(pp.read_text(encoding="utf-8"))
            proj = data.get("project") or {}
            ver = proj.get("version")
            if ver:
                return str(ver)
    except Exception:
        pass

    return "unknown"


class _Handler(BaseHTTPRequestHandler):
    server_version = "hb-packager-simple/1.0"

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (handler signature)
        path = self.path.split("?")[0]
        if path == "/healthz":
            self._send_json(200, {"ok": True})
            return
        if path == "/version":
            self._send_json(200, {"version": _read_version()})
            return
        self._send_json(404, {"error": "not found"})

    def log_message(self, format: str, *args) -> None:  # noqa: A003 (shadow built-in)
        # Quiet default stdout logging; respect ENV to enable
        if os.environ.get("HB_SERVER_VERBOSE"):
            super().log_message(format, *args)


def serve(host: str = "0.0.0.0", port: int = 8080) -> Tuple[str, int]:
    httpd = HTTPServer((host, port), _Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return host, port


if __name__ == "__main__":
    host = os.environ.get("HB_SERVER_HOST", "0.0.0.0")
    try:
        port = int(os.environ.get("HB_SERVER_PORT", "8080"))
    except Exception:
        port = 8080
    serve(host, port)



from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import time
import webbrowser
import urllib.request
from pathlib import Path
from typing import Optional, Union
import threading


def _configure_logging() -> logging.Logger:
    log_dir = Path.home() / "hb_packager"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"

    logger = logging.getLogger("hb_packager.app")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


def _is_port_open(port: int, host: str = "127.0.0.1", timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False


def _wait_for_port(port: int, host: str = "127.0.0.1", timeout_s: float = 10.0, step_s: float = 0.2) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _is_port_open(port, host, timeout_s=step_s):
            return True
        time.sleep(step_s)
    return _is_port_open(port, host, timeout_s=step_s)


def _start_streamlit_on_port(port: int, logger: logging.Logger) -> Optional[Union[subprocess.Popen, threading.Thread]]:
    # Ensure importlib.metadata.version does not crash when streamlit metadata is missing in a frozen bundle
    try:  # pragma: no cover
        import importlib.metadata as _ilm  # type: ignore
        _orig_version = _ilm.version
        def _safe_version(dist_name: str) -> str:
            try:
                return _orig_version(dist_name)
            except Exception:
                if str(dist_name).lower() == "streamlit":
                    return "0.0.0"
                raise
        _ilm.version = _safe_version  # type: ignore[assignment]
    except Exception:
        pass
    env = os.environ.copy()
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    env.setdefault("HB_UI_ALLOW_SHUTDOWN", "1")

    # Resolve path to UI script via module import (robust in frozen/unfrozen)
    try:
        import hb_packager.ui_streamlit as _ui_mod  # type: ignore
        ui_path = Path(_ui_mod.__file__).resolve()
        repo_root = ui_path.parents[1]
    except Exception:
        repo_root = Path(__file__).resolve().parents[1]
        ui_path = repo_root / "hb_packager" / "ui_streamlit.py"

    # In frozen app, spawning sys.executable -m streamlit will not work.
    # Run streamlit in-process instead.
    if getattr(sys, "frozen", False):
        try:
            import streamlit.web.cli as stcli  # type: ignore
            from streamlit.web import bootstrap as stbootstrap  # type: ignore
        except Exception as exc:
            logger.exception("Streamlit import failed: %s", exc)
            return None

        def _runner() -> None:
            # Build argv for streamlit CLI
            sys.argv = [
                "streamlit",
                "run",
                str(ui_path),
                f"--server.port={port}",
                "--server.headless=false",
            ]
            try:
                # Prefer programmatic bootstrap; CLI may SystemExit immediately in frozen apps
                try:
                    stbootstrap.run(
                        str(ui_path),
                        "",  # command line
                        [],  # args
                        flag_options={
                            "server.headless": False,
                            "server.port": port,
                        },
                    )
                except Exception:
                    stcli.main()
            except SystemExit as sx:
                logger.info("Streamlit SystemExit: %s", sx)
            except Exception as exc:
                logger.exception("Streamlit exited with error: %s", exc)

        t = threading.Thread(target=_runner, name="streamlit", daemon=True)
        t.start()
        return t

    # Dev mode: spawn subprocess using current interpreter
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_path),
        f"--server.port={port}",
        "--server.headless=false",
    ]

    logger.info("Starting Streamlit: %s", " ".join(cmd))
    try:
        proc = subprocess.Popen(cmd, cwd=str(repo_root), env=env)
        return proc
    except Exception as exc:
        logger.exception("Failed to start Streamlit: %s", exc)
        return None


def main(port: int = 8501) -> int:
    logger = _configure_logging()
    # If a server already listens on the port, or find next available up to 8510
    chosen_port = port
    if _is_port_open(chosen_port):
        # try to connect to existing server
        logger.info("Detected existing server on port %s; opening browser", chosen_port)
        url = f"http://localhost:{chosen_port}"
        try:
            webbrowser.open(url)
        except Exception:
            logger.warning("Failed to open browser for %s", url)
        return 0
    else:
        for candidate in range(port, 8511):
            if not _is_port_open(candidate):
                chosen_port = candidate
                break
    url = f"http://localhost:{chosen_port}"

    # In frozen apps, run in foreground main thread to keep the app alive and capture errors
    if getattr(sys, "frozen", False):
        try:
            import hb_packager.ui_streamlit as _ui_mod  # type: ignore
            from streamlit.web import bootstrap as stbootstrap  # type: ignore
        except Exception as exc:
            logger.exception("Streamlit import failed: %s", exc)
            return 1
        ui_path = Path(_ui_mod.__file__).resolve()
        logger.info("Starting Streamlit (foreground) on %s", url)
        try:
            stbootstrap.run(
                str(ui_path),
                "",
                [],
                flag_options={
                    "server.headless": False,
                    "server.port": chosen_port,
                },
            )
            return 0
        except SystemExit as sx:
            logger.info("Streamlit exited: %s", sx)
            return int(getattr(sx, "code", 0) or 0)
        except Exception as exc:
            logger.exception("Streamlit crashed: %s", exc)
            return 1

    # Start a new Streamlit server (dev mode)
    proc_or_thread = _start_streamlit_on_port(chosen_port, logger)
    if proc_or_thread is None:
        return 1

    # Wait for HTTP to become ready, then open browser
    ready = False
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status < 500:
                    ready = True
                    break
        except Exception:
            time.sleep(0.2)
    if not ready:
        # Fallback to port check up to 20s
        ready = _wait_for_port(chosen_port, timeout_s=20.0)
    if ready:
        try:
            webbrowser.open(url)
        except Exception:
            logger.warning("Failed to open browser for %s", url)

    # Wait for subprocess to exit
    # Wait for subprocess or thread
    try:
        if isinstance(proc_or_thread, subprocess.Popen):
            rc = proc_or_thread.wait()
            logger.info("Streamlit exited with code %s", rc)
            return int(rc or 0)
        else:
            # Thread mode: keep main thread alive until process exit is requested
            while proc_or_thread.is_alive():
                time.sleep(0.5)
            logger.info("Streamlit thread exited")
            return 0
    except KeyboardInterrupt:
        logger.info("Interrupted; terminating Streamlit")
        if isinstance(proc_or_thread, subprocess.Popen):
            try:
                proc_or_thread.terminate()
            except Exception:
                pass
        return 130


if __name__ == "__main__":
    sys.exit(main())



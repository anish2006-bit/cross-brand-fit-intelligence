"""Launch both local services from a Windows checkout, without replacing artifacts."""

import argparse
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]


def wait_for_service(process, url, api=False):
    deadline = time.monotonic() + 120
    with httpx.Client(trust_env=False, timeout=4) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise SystemExit(f"Service exited before {url} became ready. Check dependencies.")
            try:
                response = client.get(url)
                if response.is_success and (not api or response.json().get("models")):
                    return
                if api and response.status_code == 503:
                    raise SystemExit("API artifacts unavailable. See README for bootstrap instructions.")
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
    raise SystemExit(f"Timed out waiting for {url}. Check the service logs.")


def stop(process):
    if process.poll() is None:
        # Windows venv launchers can wrap a second Python process.
        for child in psutil.Process(process.pid).children(recursive=True):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    api = "http://127.0.0.1:8000"
    with socket.socket() as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise SystemExit("Port 8000 is occupied. Close the existing API before restarting.")
    with socket.socket() as probe:
        probe.settimeout(0.5)
        occupied = probe.connect_ex(("127.0.0.1", 8501)) == 0
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0 if occupied else 8501))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if port != 8501:
        print("Port 8501 is occupied. Launching a separate dashboard.")
    ui = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), API_BASE_URL=api)
    env["NO_PROXY"] = "localhost,127.0.0.1"
    services = []

    def launch(*command):
        proc = subprocess.Popen([sys.executable, "-m", *command], cwd=ROOT, env=env)
        services.append(proc)
        return proc

    try:
        print("Starting FastAPI...")
        backend = launch("uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000")
        wait_for_service(backend, api + "/ready", api=True)
        print("API ready. Starting Streamlit...")
        dashboard = launch(
            "streamlit", "run", "dashboard/app.py", "--server.address=127.0.0.1",
            f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false",
        )
        wait_for_service(dashboard, ui + "/_stcore/health")
        print(f"Dashboard ready at {ui}. Press Ctrl+C to stop both services.")
        if not args.no_browser:
            webbrowser.open(ui)
        while all(proc.poll() is None for proc in services):
            time.sleep(1)
        raise SystemExit("A service stopped. Check the logs above.")
    except KeyboardInterrupt:
        print("Stopping services.")
    finally:
        for proc in reversed(services):
            stop(proc)


if __name__ == "__main__":
    main()

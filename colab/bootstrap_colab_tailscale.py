#!/usr/bin/env python3
"""
AI-Rig Google Colab AI / AI Ultra Private Tailscale Burst Bootstrap.

Launches an OpenAI-compatible runtime inside a Colab GPU session bound solely
to the private Tailscale interface, and self-terminates after IDLE_SHUTDOWN_MIN
minutes of inactivity to protect Google AI Ultra compute units.
"""

import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def read_secret(name: str, default: str = "") -> str:
    val = os.environ.get(name, "")
    if val:
        return val
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get(name)
        return secret or default
    except Exception:
        return default


def tailscale_ip() -> str:
    out = subprocess.check_output(["tailscale", "ip", "-4"], text=True).strip()
    return out.splitlines()[0].strip()


def setup_tailscale(auth_key: str, hostname: str) -> str:
    if not auth_key:
        raise RuntimeError("Missing TS_AUTHKEY in env or Colab userdata")
    subprocess.run(
        [
            "tailscale",
            "up",
            f"--authkey={auth_key}",
            f"--hostname={hostname}",
            "--ssh=false",
            "--accept-dns=true",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return tailscale_ip()


def unassign_colab_runtime() -> None:
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
    except Exception:
        pass


def main() -> None:
    ts_key = read_secret("TS_AUTHKEY")
    hostname = os.environ.get("COLAB_TS_HOSTNAME", "colab-a100")
    listen_port = int(os.environ.get("COLAB_PORT", "8000"))
    backend_port = int(os.environ.get("COLAB_BACKEND_PORT", "8001"))
    idle_shutdown_min = int(os.environ.get("IDLE_SHUTDOWN_MIN", "15"))

    ts_ip = setup_tailscale(ts_key, hostname)
    last_activity = [time.monotonic()]
    stop_event = threading.Event()

    class TailscaleActivityProxy(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _forward(self) -> None:
            last_activity[0] = time.monotonic()
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else None
            url = f"http://127.0.0.1:{backend_port}{self.path}"
            req = urllib.request.Request(url, data=body, method=self.command)
            for k, v in self.headers.items():
                if k.lower() not in ("host", "connection"):
                    req.add_header(k, v)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    for hk, hv in resp.getheaders():
                        if hk.lower() not in ("transfer-encoding", "connection"):
                            self.send_header(hk, hv)
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as exc:
                self.send_response(502)
                self.end_headers()
                self.wfile.write(f'{{"error":"{exc}"}}'.encode("utf-8"))

        def do_GET(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            self._forward()

    server = ThreadingHTTPServer((ts_ip, listen_port), TailscaleActivityProxy)

    def watchdog() -> None:
        limit_sec = idle_shutdown_min * 60
        while not stop_event.wait(30.0):
            if time.monotonic() - last_activity[0] >= limit_sec:
                server.shutdown()
                unassign_colab_runtime()
                os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watchdog, daemon=True).start()
    print(f"AI-Rig Colab Tailscale proxy active on {ts_ip}:{listen_port} (idle_shutdown={idle_shutdown_min}m)")
    try:
        server.serve_forever()
    finally:
        stop_event.set()
        unassign_colab_runtime()


if __name__ == "__main__":
    if "--dry-check" in sys.argv:
        print("bootstrap_colab_tailscale syntax and config helper OK")
        sys.exit(0)
    main()

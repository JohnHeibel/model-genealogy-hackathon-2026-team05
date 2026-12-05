"""Live dashboard of the team05 GPU server, served on your laptop.

    python3 tools/server_dashboard.py            # then open http://127.0.0.1:8765

Every few seconds it SSHes to the server (one reused connection) and runs
tools/server_snapshot.py there, which is read-only. Standard library only.

The SSH password comes from $GENEALOGY_SSH_PASSWORD, or from a .env file in the
repo or its parent folder (key GENEALOGY_SSH_PASSWORD or ssh_key).
"""

import argparse
import json
import os
import re
import stat
import subprocess
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SNAPSHOT = (HERE / "server_snapshot.py").read_text()
HOST = os.environ.get("GENEALOGY_SSH_HOST", "team05@91.239.86.82")
PORT = os.environ.get("GENEALOGY_SSH_PORT", "2222")
LOG_RE = re.compile(r"^(\d\d:\d\d) (\S+) (START|DONE|FAILED)\s+(.*)$")


def find_password() -> str | None:
    if os.environ.get("GENEALOGY_SSH_PASSWORD"):
        return os.environ["GENEALOGY_SSH_PASSWORD"]
    for env_file in (REPO / ".env", REPO.parent / ".env"):
        if env_file.is_file():
            for line in env_file.read_text().splitlines():
                key, _, value = line.partition("=")
                if key.strip() in ("GENEALOGY_SSH_PASSWORD", "ssh_key") and value:
                    return value.strip().strip("'\"")
    return None


class Poller:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.lock = threading.Lock()
        self.state: dict | None = None
        self.error: str | None = None
        self.last_ok = 0.0
        self.history: deque = deque(maxlen=720)  # (time, [util], [mem]) samples
        self.env = dict(os.environ)
        password = find_password()
        if password:
            fd, askpass = tempfile.mkstemp(prefix="genealogy-askpass-")
            with os.fdopen(fd, "w") as fh:
                fh.write('#!/bin/sh\nprintf "%s\\n" "$GENEALOGY_SSH_PASSWORD"\n')
            os.chmod(askpass, stat.S_IRWXU)
            self.env |= {
                "GENEALOGY_SSH_PASSWORD": password,
                "SSH_ASKPASS": askpass,
                "SSH_ASKPASS_REQUIRE": "force",
                "DISPLAY": self.env.get("DISPLAY", ":0"),
            }

    def ssh(self) -> dict:
        cmd = [
            "ssh",
            "-p", PORT,
            "-o", "PubkeyAuthentication=no",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=15",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={Path.home()}/.ssh/cm-genealogy-%C",
            "-o", "ControlPersist=10m",
            HOST,
            "python3 -",
        ]  # fmt: skip
        proc = subprocess.run(
            cmd,
            input=SNAPSHOT,
            capture_output=True,
            text=True,
            timeout=60,
            env=self.env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                proc.stderr.strip()[-500:] or f"ssh exit {proc.returncode}"
            )
        return json.loads(proc.stdout)

    def loop(self) -> None:
        while True:
            try:
                snap = self.ssh()
                with self.lock:
                    self.state, self.error, self.last_ok = snap, None, time.time()
                    self.history.append(
                        (
                            snap["time"],
                            [g["util"] or 0 for g in snap["gpus"]],
                            [
                                g["mem_used"] / max(g["mem_total"], 1)
                                for g in snap["gpus"]
                            ],
                        )
                    )
            except Exception as exc:  # keep polling through network blips
                with self.lock:
                    self.error = f"{type(exc).__name__}: {exc}"
            time.sleep(self.interval)

    def payload(self) -> dict:
        with self.lock:
            state = self.state or {}
            return {
                "state": state,
                "runs": parse_runs(state.get("log", [])),
                "error": self.error,
                "last_ok": self.last_ok,
                "now": time.time(),
                "history": list(self.history)[-180:],
            }


def new_run(
    agent: str, name: str, gpu: str | None, start: str | None, what: str, status: str
) -> dict:
    return {
        "agent": agent,
        "name": name,
        "gpu": gpu,
        "start": start,
        "what": what,
        "status": status,
        "end": None,
        "result": None,
    }


def parse_runs(lines: list[str]) -> list[dict]:
    """Pair START lines with their DONE/FAILED by (agent, run name)."""
    runs: list[dict] = []
    open_runs: dict[tuple[str, str], dict] = {}
    for line in lines:
        m = LOG_RE.match(line)
        if not m:
            continue
        hhmm, agent, status, rest = m.groups()
        head, _, text = rest.partition(":")
        words = head.split()
        gpu = next((w for w in words if re.fullmatch(r"gpus?[\d,\-]+", w)), None)
        name = " ".join(w for w in words if w != gpu) or "(unnamed)"
        key = (agent, name)
        if status == "START":
            run = new_run(agent, name, gpu, hhmm, text.strip(), "running")
            runs.append(run)
            open_runs[key] = run
        else:
            run = open_runs.pop(key, None)
            if run is None:
                run = new_run(agent, name, gpu, None, "", "")
                runs.append(run)
            run |= {"status": status.lower(), "end": hhmm, "result": text.strip()}
    return list(reversed(runs))


def make_handler(poller: Poller) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                body = json.dumps(poller.payload()).encode()
                ctype = "application/json"
            elif self.path in ("/", "/index.html"):
                body = PAGE.encode()
                ctype = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


PAGE = (HERE / "server_dashboard.html").read_text()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--interval", type=float, default=5.0, help="seconds between polls"
    )
    args = parser.parse_args()
    poller = Poller(args.interval)
    threading.Thread(target=poller.loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(poller))
    print(
        f"team05 dashboard on http://127.0.0.1:{args.port}  (Ctrl-C to stop)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

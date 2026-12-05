"""Read-only snapshot of the team05 GPU server, printed as JSON.

Runs ON the server (sent over SSH by tools/server_dashboard.py). Uses only the
standard library and never writes anything, takes no locks and kills nothing.
"""

import json
import os
import re
import shutil
import subprocess
import time
from typing import Any

HOME = os.path.expanduser("~")
LOCK_DIR = os.path.join(HOME, "shared", "locks")
LOG_PATH = os.path.join(HOME, "shared", "LOG.md")
IGNORE = re.compile(
    r"^(sshd|-?bash|bash -i|/bin/bash -i|ps |\(sd-pam\)|/usr/lib/systemd/systemd"
    r"|/usr/bin/dbus-daemon|sleep |python3 -$|/opt/genealogy-hackathon/team-session)"
)


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpus() -> list[dict]:
    out = run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.total,"
            "utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
    )
    rows: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 8:
            continue
        rows.append(
            {
                "index": int(f[0]),
                "uuid": f[1],
                "name": f[2],
                "mem_used": float(f[3]),
                "mem_total": float(f[4]),
                "util": float(f[5]) if f[5].replace(".", "").isdigit() else None,
                "temp": float(f[6]) if f[6].replace(".", "").isdigit() else None,
                "power": float(f[7]) if f[7].replace(".", "").isdigit() else None,
                "procs": [],
            }
        )
    by_uuid = {g["uuid"]: g for g in rows}
    apps = run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in apps.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[0] in by_uuid and f[1].isdigit():
            by_uuid[f[0]]["procs"].append({"pid": int(f[1]), "mem": float(f[2])})
    return rows


def read_env(pid: int, key: str) -> str | None:
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            for item in fh.read().split(b"\0"):
                if item.startswith(key.encode() + b"="):
                    return item.split(b"=", 1)[1].decode(errors="replace")
    except OSError:
        pass
    return None


def processes() -> list[dict]:
    out = run(
        ["ps", "-u", str(os.getuid()), "-o", "pid=,ppid=,etimes=,pcpu=,rss=,args="]
    )
    me = os.getpid()
    procs = []
    for line in out.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        pid, ppid, etimes, pcpu, rss, args = parts
        pid_i = int(pid)
        if pid_i == me or int(ppid) == me or IGNORE.search(args):
            continue
        try:
            cwd = os.readlink(f"/proc/{pid_i}/cwd")
        except OSError:
            cwd = None
        agent = None
        if cwd and cwd.startswith(os.path.join(HOME, "agents") + "/"):
            agent = cwd.split("/")[4] if len(cwd.split("/")) > 4 else None
        procs.append(
            {
                "pid": pid_i,
                "ppid": int(ppid),
                "elapsed_s": int(etimes),
                "cpu": float(pcpu),
                "rss_mb": int(rss) / 1024,
                "args": args[:400],
                "cwd": cwd,
                "agent": agent,
                "cuda_visible": read_env(pid_i, "CUDA_VISIBLE_DEVICES"),
            }
        )
    return procs


def locks() -> list[dict]:
    if not os.path.isdir(LOCK_DIR):
        return []
    held: dict[int, int] = {}
    try:
        with open("/proc/locks") as fh:
            for line in fh:
                # e.g. "3: FLOCK  ADVISORY  WRITE 12345 fd:01:6815748 0 EOF"
                f = line.split()
                if len(f) >= 6 and f[1] == "FLOCK":
                    pid = int(f[4]) if f[4].lstrip("-").isdigit() else -1
                    inode = int(f[5].split(":")[-1])
                    held[inode] = pid
    except OSError:
        pass
    result = []
    for name in sorted(os.listdir(LOCK_DIR)):
        path = os.path.join(LOCK_DIR, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        pid = held.get(st.st_ino)
        cmd = None
        if pid and pid > 0:
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fh:
                    cmd = fh.read().replace(b"\0", b" ").decode(errors="replace")[:300]
            except OSError:
                pass
        result.append({"name": name, "held": pid is not None, "pid": pid, "cmd": cmd})
    return result


def log_tail(n: int = 60) -> list[str]:
    try:
        with open(LOG_PATH) as fh:
            lines = [ln.rstrip("\n") for ln in fh if re.match(r"^\d\d:\d\d ", ln)]
        return lines[-n:]
    except OSError:
        return []


def sessions() -> list[str]:
    return [ln for ln in run(["who"]).splitlines() if ln.strip()]


def main() -> None:
    du = shutil.disk_usage(HOME)
    agents_dir = os.path.join(HOME, "agents")
    print(
        json.dumps(
            {
                "time": time.time(),
                "gpus": gpus(),
                "processes": processes(),
                "locks": locks(),
                "log": log_tail(),
                "sessions": sessions(),
                "agents": sorted(os.listdir(agents_dir))
                if os.path.isdir(agents_dir)
                else [],
                "disk": {"free_gb": du.free / 1e9, "total_gb": du.total / 1e9},
                "load": os.getloadavg(),
            }
        )
    )


if __name__ == "__main__":
    main()

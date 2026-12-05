"""Learn the evaluator's scoring rule from dry runs on the public students (their labels are public; dry runs use
no submission slot). Each probe sends one body covering all public students and records the per-student scores.

  python challenge/probe_scoring.py --students challenge/students.json --out challenge/probes.jsonl [--only NAME,...]

TEAM_API_KEY comes from the environment or ~/.config/genealogy/team_api_key (one token on one line); it is never
printed. GENEALOGY_SERVER_URL defaults to https://llmgenealogy.com.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

CAPS = ["reasoning", "math", "IF", "agentic"]


def team_key() -> str:
    k = os.environ.get("TEAM_API_KEY", "").strip()
    if not k:
        raw = Path("~/.config/genealogy/team_api_key").expanduser().read_text().strip()
        if len(raw.split()) != 1:
            raise SystemExit("~/.config/genealogy/team_api_key must hold the key alone (one token)")
        k = raw
    return k


def dry_run(body: dict) -> dict:
    url = (
        os.environ.get("GENEALOGY_SERVER_URL", "https://llmgenealogy.com").rstrip("/") + "/v1/submissions?dry_run=true"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(body, allow_nan=False).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "team05-probe/0.1"},
    )
    req.add_unredirected_header("Authorization", f"Bearer {team_key()}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return dict(
            http_error=e.code,
            detail=e.read().decode()[:500],
            retry_after=e.headers.get("Retry-After"),
        )


def probes(pub: dict) -> dict[str, dict]:
    """name -> body. pub: {repo: entry with labels, tokens}."""
    out = {}

    def each(f):
        return {repo: f(e) for repo, e in pub.items()}

    def grid(e, v):
        return {c: {t: v(e, c, t) for t in e["labels"][c]} for c in CAPS}

    out["zero"] = each(lambda e: {})
    out["truth_p1"] = each(lambda e: grid(e, lambda e, c, t: float(e["labels"][c][t])))
    out["truth_amount_exact"] = each(
        lambda e: grid(
            e,
            lambda e, c, t: {"mean": e["tokens"][c][t], "variance": 1e-6} if e["labels"][c][t] else 0.0,
        )
    )
    out["truth_amount_novar"] = each(
        lambda e: grid(e, lambda e, c, t: {"mean": e["tokens"][c][t]} if e["labels"][c][t] else 0.0)
    )
    out["truth_amount_100M_var1e4"] = each(
        lambda e: grid(
            e,
            lambda e, c, t: {"mean": 100.0, "variance": 1e4} if e["labels"][c][t] else 0.0,
        )
    )
    out["truth_p09"] = each(lambda e: grid(e, lambda e, c, t: 0.9 if e["labels"][c][t] else 0.0))
    out["truth_p1_neg01"] = each(lambda e: grid(e, lambda e, c, t: 1.0 if e["labels"][c][t] else 0.1))
    out["half"] = each(lambda e: grid(e, lambda e, c, t: 0.5))
    out["all_one"] = each(lambda e: grid(e, lambda e, c, t: 1.0))
    out["base_rate_012"] = each(lambda e: grid(e, lambda e, c, t: 0.12))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--pause", type=float, default=2.0)
    ap.add_argument(
        "--predictions",
        default=None,
        help="dry-run this predictions.json (public students only)",
    )
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())["students"]
    pub = {e["repo"]: e for e in S.values() if e["split"] == "public" and "labels" in e}
    P = probes(pub)
    if a.predictions:
        body = json.loads(Path(a.predictions).read_text())
        P = {f"file:{a.predictions}": {k: v for k, v in body.items() if k in pub}}
    names = a.only.split(",") if a.only else list(P)
    with open(a.out, "a") as f:
        for name in names:
            r = dry_run(P[name])
            rec = dict(probe=name, ts=time.time(), response=r)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            per = r.get("public_student_scores") or {}
            short = {k.split("/")[1][:8]: v for k, v in per.items()}
            print(f"{name:28s} public_score={r.get('public_score')} {short if short else r}")
            time.sleep(a.pause)


if __name__ == "__main__":
    main()

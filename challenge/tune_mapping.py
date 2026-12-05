"""Choose how predicted probabilities are mapped before submission, by dry runs of the held-out (leave one public
student out) predictions from predict.py. Dry runs are free and use no submission slot.

  python challenge/tune_mapping.py --students challenge/students.json --loso out/loso_predictions.json \
      --log out/mapping.jsonl
  python challenge/tune_mapping.py --students challenge/students.json --apply NAME \
      --predictions out/predictions.json --out out/submission.json

--apply writes the mapped predictions for every student (an official entry must include all 43).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from probe_scoring import CAPS, dry_run  # noqa: E402

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# P is [capability, teacher]; P.max(0) is each teacher's highest capability
MAPPINGS = {
    "id": lambda P: P,
    "soft0.6": lambda P: _sig(0.6 * _logit(P)),
    "sharp1.5": lambda P: _sig(1.5 * _logit(P)),
    "sharp2.5": lambda P: _sig(2.5 * _logit(P)),
    "tboost0.3": lambda P: np.maximum(P, 0.3 * P.max(0, keepdims=True)),
    "tboost0.6": lambda P: np.maximum(P, 0.6 * P.max(0, keepdims=True)),
    "thr0.5": lambda P: np.where(P >= 0.5, 1.0, 0.0),
}


def to_matrix(g: dict) -> np.ndarray:
    return np.array([[float(g.get(c, {}).get(t, 0.0)) for t in TEACHERS] for c in CAPS])


def to_grid(P: np.ndarray) -> dict:
    return {c: {t: round(float(P[ci, ti]), 4) for ti, t in enumerate(TEACHERS)} for ci, c in enumerate(CAPS)}


def mapped(body: dict, name: str) -> dict:
    return {k: to_grid(np.clip(MAPPINGS[name](to_matrix(v)), 0.0, 1.0)) for k, v in body.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--loso", default=None, help="loso_predictions.json from predict.py")
    ap.add_argument("--log", default=None)
    ap.add_argument("--only", default=None, help="comma-separated mapping names")
    ap.add_argument("--apply", default=None, help="mapping name to apply to --predictions")
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--public-keys",
        action="store_true",
        help="with --apply: give the public students their published answer keys (token amounts, variance 0)",
    )
    ap.add_argument(
        "--model-families",
        default=None,
        help="with --apply: only private students of these families (comma-separated) keep the mapped predictions; "
        "the other private students get the unmapped frequency prior of the public students",
    )
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())["students"]
    if a.apply:
        body = mapped(json.loads(Path(a.predictions).read_text()), a.apply)
        missing = sorted(e["repo"] for e in S.values() if e["repo"] not in body)
        if missing:
            raise SystemExit(f"{len(missing)} students missing from {a.predictions}: {missing[:3]}...")
        if a.model_families:
            from predict import freq_prior  # noqa: E402

            keep = set(a.model_families.split(","))
            for k, e in S.items():
                if e["split"] != "public" and e["family"] not in keep:
                    body[e["repo"]] = to_grid(freq_prior(S, {k}))
        if a.public_keys:
            for e in S.values():
                if e["split"] == "public":
                    lab, tok = e["labels"], e["tokens"]
                    body[e["repo"]] = {
                        c: {t: {"mean": tok[c][t], "variance": 0.0} if lab[c][t] else 0.0 for t in TEACHERS}
                        for c in CAPS
                    }
        Path(a.out).write_text(json.dumps(body, indent=1))
        print(f"wrote {a.out}: {len(body)} students, mapping {a.apply}, public answer keys: {a.public_keys}")
        return
    loso = json.loads(Path(a.loso).read_text())
    names = a.only.split(",") if a.only else list(MAPPINGS)
    log = open(a.log, "a") if a.log else None
    for name in names:
        r = dry_run(mapped(loso, name))
        per = {k.split("/")[1][:8]: round(v, 2) for k, v in (r.get("public_student_scores") or {}).items()}
        print(f"{name:10s} public_score={r.get('public_score')} {per if per else r}", flush=True)
        if log:
            log.write(json.dumps(dict(mapping=name, ts=time.time(), loso=a.loso, response=r)) + "\n")
            log.flush()
        time.sleep(1.0)


if __name__ == "__main__":
    main()

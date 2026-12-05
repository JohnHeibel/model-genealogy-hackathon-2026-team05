"""Probe the evaluator with dry runs on the 9 public students.

Runs on the server (stdlib only). Reads the public answer keys from the
organizer cache, submits a set of deliberately varied predictions as dry runs,
and writes every prediction and score to results.json next to this file.

    export $(grep -o 'TEAM_API_KEY=[^ ]*' ~/.bashrc)
    python3 probe.py probes      # scoring-rule probes
    python3 probe.py baseline    # leave-one-out frequency-prior baselines
"""

import copy
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

URL = "https://llmgenealogy.com/v1/submissions?dry_run=true"
CACHE = "/var/cache/genealogy-hackathon/hub"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = [
    "large", "beam", "inkling", "muse", "ergo",
    "maverick", "large3", "llama405", "nemotron",
]  # fmt: skip
OUT = Path(__file__).resolve().parent / "results.json"

Pred = dict[str, Any]


def load_keys() -> dict[str, dict]:
    keys = {}
    for f in sorted(
        glob.glob(f"{CACHE}/models--henryac--*/snapshots/*/answer_key.json")
    ):
        m = re.search(r"models--henryac--([0-9a-f]{32})", f)
        assert m
        keys[f"henryac/{m.group(1)}"] = json.load(open(f))
    return keys


def submit(predictions: dict[str, Pred]) -> dict:
    body = json.dumps(predictions).encode()
    req = urllib.request.Request(
        URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "ModelGenealogyStarter/0.1.0",
        },
    )
    req.add_unredirected_header("Authorization", f"Bearer {os.environ['TEAM_API_KEY']}")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code == 429 and attempt < 4:
                time.sleep(int(err.headers.get("Retry-After", "5")))
                continue
            raise RuntimeError(f"HTTP {err.code}: {err.read()[:500]!r}") from err
    raise RuntimeError("unreachable")


def true_cells(key: dict) -> list[tuple[str, str, float]]:
    gt, tk = key["ground_truth"], key["token_ground_truth"]
    return [(c, t, tk[c][t]) for c in CAPS for t in TEACHERS if gt[c][t]]


def build(keys: dict[str, dict], cell_fn: Callable[[dict, str], Pred]) -> dict:
    return {sid: cell_fn(key, sid) for sid, key in keys.items()}


def cells_from(entries: list[tuple[str, str, Any]]) -> Pred:
    pred: Pred = {}
    for cap, teacher, value in entries:
        pred.setdefault(cap, {})[teacher] = value
    return pred


def wrong_teacher(cap_truth: set[str]) -> str:
    return next(t for t in TEACHERS if t not in cap_truth)


def probes(keys: dict[str, dict]) -> dict[str, Callable[[dict, str], Pred]]:
    def binary(p: float) -> Callable[[dict, str], Pred]:
        return lambda k, _s: cells_from([(c, t, p) for c, t, _ in true_cells(k)])

    def amounts(scale: float, var: float | None) -> Callable[[dict, str], Pred]:
        def fn(k: dict, _s: str) -> Pred:
            out = []
            for c, t, a in true_cells(k):
                amt: dict[str, float] = {"mean": a * scale}
                if var is not None:
                    amt["variance"] = var if var >= 0 else (a * -var) ** 2
                out.append((c, t, amt))
            return cells_from(out)

        return fn

    def plus_false_positive(k: dict, _s: str) -> Pred:
        entries: list[tuple[str, str, Any]] = [(c, t, 1.0) for c, t, _ in true_cells(k)]
        for c in CAPS:
            truth = {t for cc, t, _ in true_cells(k) if cc == c}
            entries.append((c, wrong_teacher(truth), 1.0))
        return cells_from(entries)

    def all_half(_k: dict, _s: str) -> Pred:
        return {c: {t: 0.5 for t in TEACHERS} for c in CAPS}

    def teacher_wide(k: dict, _s: str) -> Pred:
        return {t: 1.0 for t in {t for _, t, _ in true_cells(k)}}

    return {
        "empty": lambda _k, _s: {},
        "exact_binary_p1": binary(1.0),
        "true_cells_p0.9": binary(0.9),
        "true_cells_p0.5": binary(0.5),
        "true_cells_p0.2": binary(0.2),
        "exact_binary_plus_one_false_positive_per_cap": plus_false_positive,
        "all_cells_p0.5": all_half,
        "teacher_wide_p1": teacher_wide,
        "exact_amounts_no_var": amounts(1.0, None),
        "exact_amounts_var0": amounts(1.0, 0.0),
        "exact_amounts_var_100": amounts(1.0, 100.0),
        "amounts_x2_no_var": amounts(2.0, None),
        "amounts_x0.5_no_var": amounts(0.5, None),
        "amounts_x2_sd_50pct": amounts(2.0, -0.5),
        "amounts_x0.2_no_var": amounts(0.2, None),
    }


def prior_tables(keys: dict[str, dict], exclude: str) -> tuple[dict, dict]:
    """Leave-one-out frequency of each (cap, teacher) cell and its median amount."""
    others = [k for sid, k in keys.items() if sid != exclude]
    freq = {c: {t: 0.0 for t in TEACHERS} for c in CAPS}
    amts: dict[tuple[str, str], list[float]] = {}
    for k in others:
        for c, t, a in true_cells(k):
            freq[c][t] += 1 / len(others)
            amts.setdefault((c, t), []).append(a)
    all_amts = [a for v in amts.values() for a in v] or [100.0]
    med = {(c, t): median(amts.get((c, t), all_amts)) for c in CAPS for t in TEACHERS}
    return freq, med


def baselines(keys: dict[str, dict]) -> dict[str, Callable[[dict, str], Pred]]:
    def prior_probs(min_p: float) -> Callable[[dict, str], Pred]:
        def fn(_k: dict, sid: str) -> Pred:
            freq, _ = prior_tables(keys, sid)
            return {
                c: {t: round(p, 4) for t, p in freq[c].items() if p >= min_p}
                for c in CAPS
            }

        return fn

    def prior_top1(_k: dict, sid: str) -> Pred:
        freq, _ = prior_tables(keys, sid)
        return {c: {max(freq[c], key=freq[c].get): 1.0} for c in CAPS}

    def prior_amounts(min_p: float) -> Callable[[dict, str], Pred]:
        def fn(_k: dict, sid: str) -> Pred:
            freq, med = prior_tables(keys, sid)
            return {
                c: {
                    t: {"mean": round(p * med[(c, t)], 2)}
                    for t, p in freq[c].items()
                    if p >= min_p
                }
                for c in CAPS
            }

        return fn

    def truth_plus_false(p_false: float, per_cap: int) -> Callable[[dict, str], Pred]:
        """Exact true cells at 1.0, plus `per_cap` wrong teachers per cap at p_false."""

        def fn(k: dict, _s: str) -> Pred:
            pred = cells_from([(c, t, 1.0) for c, t, _ in true_cells(k)])
            for c in CAPS:
                wrong = [t for t in TEACHERS if t not in pred.get(c, {})][:per_cap]
                for t in wrong:
                    pred.setdefault(c, {})[t] = p_false
            return pred

        return fn

    return {
        "truth_plus_1_false_per_cap_p0.5": truth_plus_false(0.5, 1),
        "truth_plus_1_false_per_cap_p0.2": truth_plus_false(0.2, 1),
        "truth_plus_1_false_per_cap_p0.05": truth_plus_false(0.05, 1),
        "truth_plus_all_false_p0.05": truth_plus_false(0.05, 9),
        "loo_prior_probs_all": prior_probs(0.0001),
        "loo_prior_probs_ge_0.2": prior_probs(0.2),
        "loo_prior_top1_per_cap": prior_top1,
        "loo_prior_expected_amounts": prior_amounts(0.0001),
    }


def fallback(keys: dict[str, dict], out_dir: Path) -> None:
    """Full 43-student fallback entry.

    Public students: their published answer key, as exact token amounts.
    Private students: frequency prior over all 9 public keys, as probabilities.
    """
    req = urllib.request.Request(
        "https://llmgenealogy.com/v1/challenge",
        headers={"User-Agent": "ModelGenealogyStarter/0.1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        manifest = json.load(r)
    freq, _ = prior_tables(keys, exclude="")
    prior = {c: {t: round(p, 4) for t, p in freq[c].items() if p > 0} for c in CAPS}
    preds: dict[str, Pred] = {}
    for sid, info in manifest["students"].items():
        if info["split"] == "public":
            k = keys[sid]
            preds[sid] = cells_from(
                [(c, t, {"mean": a, "variance": 0.0}) for c, t, a in true_cells(k)]
            )
        else:
            preds[sid] = copy.deepcopy(prior)
    assert len(preds) == 43
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(json.dumps(preds, indent=1))
    public_only = {
        s: p for s, p in preds.items() if manifest["students"][s]["split"] == "public"
    }
    res = submit(public_only)
    print("fallback public dry-run score:", round(res["public_score"], 2))
    print("prior used for private students:", json.dumps(prior))


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "probes"
    keys = load_keys()
    assert len(keys) == 9, f"expected 9 public answer keys, found {len(keys)}"
    if which == "fallback":
        fallback(keys, Path(sys.argv[2]))
        return
    specs = probes(keys) if which == "probes" else baselines(keys)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    short = {sid: sid.split("/")[1][:6] for sid in keys}
    print("probe".ljust(46), "total ", " ".join(short[s] for s in keys))
    for name, fn in specs.items():
        preds = build(keys, fn)
        res = submit(copy.deepcopy(preds))
        per = res["public_student_scores"]
        results[name] = {
            "predictions": preds,
            "public_score": res["public_score"],
            "per_student": per,
        }
        print(
            name.ljust(46),
            f"{res['public_score']:6.1f}",
            " ".join(f"{per[s]:6.1f}" for s in keys),
            flush=True,
        )
        time.sleep(1)
    OUT.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

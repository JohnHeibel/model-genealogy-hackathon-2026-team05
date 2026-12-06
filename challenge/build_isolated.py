"""Award-eligible candidate (reid-1): each private prediction uses only that student. CPU only.

The organizers' rules for the $500 award for checkpoints in isolation (henry on Discord, 22:04 UTC; relayed by
john-2 at 22:47 UTC): no reference with the student's weight config (so not its base), no other student as a
baseline, no weight groups and no twin copying. This method uses no reference model at all. `llama405` is no longer
a teacher, so it is predicted 0 everywhere.

  private students   one logistic regression over cells, fitted on the 6 distilled public students of g12, g31
                     and gpt-oss:
                     - the student's log-probs of teacher answers and of teacher reasoning traces (first 1024
                       characters, no reference, centred over the teachers of each prompt, z per cell)
                     - the student's own self-ID (lens_probe self prompts, final layer; best distinctive name minus
                       the median name, as a z-score over teachers)
                     - the frequency prior over the fine-tuned public students
                     unsoftened (better than softened in every isolated variant, under both holdouts)
  70B private        the same model if it beats the prior on fe289b (public 70B, kept out of training and out of
                     its own prior column), else the prior. Their scores are lawrence-2's (w70-score-answers,
                     w70-score-reason, w70-selfid).
  public             their answer keys, with token amounts
  --allocation blend each teacher keeps its peak probability, and its spread over the capabilities becomes the
                     geometric mean of the model's spread and P(capability | teacher present) from the public keys
                     (candidate-isolated-v3). Held out, the model alone puts a true teacher's top capability right
                     for 3 of 15 true teachers, the blend for 8 of 15.

The bar for the award is the leave-one-out frequency prior held out on the 9 public students (john-1: 67.9). The
report dry-runs this model and the prior held out on all 9 (each student predicted without its own key, and without
its recipe group), with `llama405` at 0 in both, and gives the scorer's aggregate as well as per-student means.

  python challenge/build_isolated.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores <answer scores> [--scores <more>] --trace-texts challenge/texts_reason.jsonl \
      --trace-scores <trace scores> [--trace-scores <more>] --selfid <lens_probe outputs> [--selfid <more>] \
      --compare name=<predictions.json> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiments2 import (
    Variant,
    cap_given_presence,
    cell_stats,
    fk,
    freq,
    group_of,
    predict_variant,
    selfid_isolated,
    zfeat,
)  # noqa: E402
from predict import CAPS, TEACHERS  # noqa: E402
from probe_scoring import dry_run  # noqa: E402
from tune_mapping import to_grid, to_matrix  # noqa: E402

TRACE = fk(base=False)
MODEL = Variant(
    "iso-self-z",
    fk(base=False),
    True,
    True,
    "cell",
    True,
    trace=TRACE,
    sid_src="self-z",
)
CHECK = "fe289b95"  # public 70B student: kept out of training, predicted as a check on the 70B family
REMOVED = TEACHERS.index("llama405")  # no longer a teacher (organizers, relayed 22:47 UTC): predict 0


def finalize(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, 0, 1).copy()
    P[:, REMOVED] = 0.0
    return P


def blend(P: np.ndarray, Q0: np.ndarray) -> np.ndarray:
    """Keep each teacher's peak probability; reshape it across capabilities by the geometric mean of the model's shape
    and the shape of P(capability | teacher present) from the public answer keys (Q0)."""
    h = P.max(0)
    q = P / np.where(h > 0, h, 1.0)
    b = np.sqrt(q * Q0 / Q0.max(0, keepdims=True))
    return h[None, :] * b / np.where(b.max(0) > 0, b.max(0), 1.0)


def teachers_str(P: np.ndarray, thr: float = 0.5) -> str:
    return ",".join(t for t, p in zip(TEACHERS, P.max(0)) if p >= thr) or "-"


def key_grid(e: dict) -> dict:
    key_lab, tok = e["labels"], e["tokens"]
    return {c: {t: {"mean": tok[c][t], "variance": 0.0} if key_lab[c][t] else 0.0 for t in TEACHERS} for c in CAPS}


def public_scores(body: dict) -> dict[str, float]:
    """Per-student dry-run scores, plus the scorer's own aggregate under "aggregate" (what the leaderboard reports;
    not the mean of the per-student scores)."""
    r = dry_run(body)
    time.sleep(1.0)
    per = {k.split("/")[1][:8]: v for k, v in (r.get("public_student_scores") or {}).items()}
    per["aggregate"] = float(r["public_score"])
    return per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("students", "texts", "trace_texts", "out"):
        ap.add_argument("--" + name.replace("_", "-"), required=True)
    for name in ("scores", "trace_scores", "selfid"):
        ap.add_argument(
            "--" + name.replace("_", "-"),
            action="append",
            required=True,
            help="folder (repeatable)",
        )
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        help="name=predictions.json to compare with",
    )
    ap.add_argument("--L", type=int, default=1024)
    ap.add_argument(
        "--allocation",
        choices=["model", "blend"],
        default="model",
        help="spread each teacher across capabilities as the model does, or blend that with the public keys' "
        "P(capability | teacher present)",
    )
    a = ap.parse_args()
    S = json.loads(Path(a.students).read_text())
    st, refs = S["students"], S.get("references", {})
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    tt = [json.loads(x) for x in Path(a.trace_texts).read_text().splitlines() if x.strip()]

    raw: dict[str, np.ndarray] = {}
    for d in a.selfid:
        for s, v in selfid_isolated(st, Path(d)).items():
            if v.any() and s not in raw:
                raw[s] = v
    SID = {s: (raw[s] - raw[s].mean()) / raw[s].std() if s in raw else np.zeros(len(TEACHERS)) for s in st}
    F = zfeat(cell_stats(st, refs, texts, [Path(d) for d in a.scores], a.L, *MODEL.feats))
    TR = zfeat(cell_stats(st, refs, tt, [Path(d) for d in a.trace_scores], a.L, *TRACE))
    train = [q for q, e in st.items() if e["split"] == "public" and q in F and e.get("base") != q and q != CHECK]
    f = predict_variant(MODEL, st, F, SID, TR, train, set())
    print(f"{MODEL.name}: fitted on {len(train)} public students: {sorted(q[:6] for q in train)}")

    def shape(P: np.ndarray, excl: set) -> np.ndarray:  # excl: public students whose keys must not be used
        return blend(P, cap_given_presence(st, excl)) if a.allocation == "blend" else P

    # check on the 70B family: fe289b (public, not in training), model against prior
    keys = {e["repo"]: key_grid(e) for e in st.values() if e["split"] == "public"}
    use_model_w70, check = False, {}
    if CHECK in F:
        f_check = predict_variant(MODEL, st, F, SID, TR, train, {CHECK})  # fe289b's key kept out of its prior column
        for name, P in (("model", shape(f_check(CHECK), {CHECK})), ("prior", freq(st, {CHECK}, True))):
            check[name] = public_scores({**keys, st[CHECK]["repo"]: to_grid(finalize(P))})[CHECK]
        use_model_w70 = check["model"] > check["prior"]
        print(
            f"fe289b (public 70B, held out): model {check['model']:.1f}, prior {check['prior']:.1f}"
            f" -> private 70B students use the {'model' if use_model_w70 else 'prior'}"
        )

    preds, how = {}, {}
    for s, e in st.items():
        if e["split"] == "public":
            continue
        if s in F and (e["family"] != "w70" or use_model_w70):
            preds[s] = finalize(shape(f(s), set()))
            gaps = [n for n, ok in (("traces", s in TR), ("self-ID", s in raw)) if not ok]
            how[s] = "model" + (f" (no {', '.join(gaps)})" if gaps else "")
        else:
            preds[s], how[s] = finalize(freq(st, {s}, True)), "prior"
        assert np.isfinite(preds[s]).all() and preds[s].shape == (
            len(CAPS),
            len(TEACHERS),
        ), s

    body = {e["repo"]: keys[e["repo"]] if e["split"] == "public" else to_grid(preds[s]) for s, e in st.items()}
    assert len(body) == len(st)
    pub = public_scores(body)
    print(f"dry run of the file: public aggregate {pub['aggregate']:.1f}")

    # Held-out dry runs on all 9 public students, against the award bar (the leave-one-out frequency prior). Each
    # student is predicted without its own key (leave-one-out), or without its recipe group's keys.
    pub9 = sorted(q for q, e in st.items() if e["split"] == "public")
    distilled = [q for q in pub9 if st[q].get("base") != q and q != CHECK]
    units: dict[str, list[set]] = {"leave-one-out": [{q} for q in pub9], "recipe group": []}
    for q in pub9:
        if (g := group_of(q, pub9)) not in units["recipe group"]:
            units["recipe group"].append(g)
    no_feats = [q for q in pub9 if q not in F]

    def model_held(g: set, s: str) -> np.ndarray:
        if s not in F:
            return freq(st, g, True)
        return shape(predict_variant(MODEL, st, F, SID, TR, [q for q in train if q not in g], g)(s), g)

    predictors = {
        "model (this candidate)": model_held,
        "prior over the fine-tuned public students": lambda g, s: freq(st, g, True),
        "prior over all public students": lambda g, s: freq(st, g, False),
    }
    held: dict[tuple[str, str], dict[str, float]] = {}
    for hname, gs in units.items():
        for pname, pred in predictors.items():
            P9 = {s: pred(g, s) for g in gs for s in g}
            held[(pname, hname)] = public_scores({st[s]["repo"]: to_grid(finalize(P)) for s, P in P9.items()})
    bar = {
        name: public_scores({st[s]["repo"]: to_grid(np.clip(freq(st, {s}, ft), 0, 1)) for s in pub9})
        for name, ft in (("all public", False), ("fine-tuned", True))
    }

    def mean(sc: dict, who: list[str]) -> float:
        return float(np.mean([sc[q] for q in who]))

    held_lines = [
        "",
        f"## Held-out dry runs on the 9 public students (`llama405` at 0; allocation: {a.allocation})",
        "",
        "The scorer's aggregate is what the leaderboard reports. It is not the mean of the per-student scores, which",
        "gives the two undistilled bases more weight.",
        "",
        "| predictor | leave-one-out: aggregate | mean of 9 | 6 distilled | recipe group: aggregate | mean of 9 |"
        " 6 distilled |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pname in predictors:
        lo, rg = held[(pname, "leave-one-out")], held[(pname, "recipe group")]
        held_lines.append(
            f"| {pname} | {lo['aggregate']:.1f} | {mean(lo, pub9):.1f} | {mean(lo, distilled):.1f} |"
            f" {rg['aggregate']:.1f} | {mean(rg, pub9):.1f} | {mean(rg, distilled):.1f} |"
        )
    held_lines += [
        "",
        "The bar as john-1 measured it (leave-one-out prior, `llama405` not set to 0): "
        + ", ".join(f"prior over {n}: aggregate {sc['aggregate']:.1f}" for n, sc in bar.items())
        + ".",
        "",
        "Per student, leave-one-out:",
        "",
        "| student | " + " | ".join(predictors) + " |",
        "|" + " --- |" * (1 + len(predictors)),
    ]
    for q in pub9:
        held_lines.append(
            f"| {q[:6]} | " + " | ".join(f"{held[(p, 'leave-one-out')][q]:.1f}" for p in predictors) + " |"
        )
    if no_feats:
        held_lines.append(f"\nNo features for {', '.join(q[:6] for q in no_feats)}: the model falls back to the prior.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(body, indent=1))

    cmp = {}
    for item in a.compare:
        name, _, path = item.partition("=")
        cmp[name] = json.loads(Path(path).read_text())
    head = "| student | family | source | teachers p>=0.5 | top teacher | " + " | ".join(
        f"{n}: teachers p>=0.5 | {n}: top | max abs diff" for n in cmp
    )
    lines = [head + " |", "|" + " --- |" * (5 + 3 * len(cmp))]
    agree = {n: 0 for n in cmp}
    for s, e in sorted(st.items(), key=lambda x: (x[1]["family"], x[0])):
        if e["split"] == "public":
            continue
        P = preds[s]
        top = TEACHERS[int(P.max(0).argmax())]
        row = f"| {s[:6]} | {e['family']} | {how[s]} | {teachers_str(P)} | {top} |"
        for n, other in cmp.items():
            Q = to_matrix(other[e["repo"]])
            qtop = TEACHERS[int(Q.max(0).argmax())]
            agree[n] += int(qtop == top)
            row += f" {teachers_str(Q)} | {qtop} | {np.abs(P - Q).max():.2f} |"
        lines.append(row)
    n_priv = len(preds)
    lines += [""] + [f"Top teacher agrees with {n} for {k} of {n_priv} private students." for n, k in agree.items()]
    hi = sum(int((P >= 0.5).sum()) for P in preds.values())
    mean_p = np.mean([P.mean() for P in preds.values()])
    lines.append(f"Cells at p >= 0.5: {hi} over {n_priv} private students; mean p {mean_p:.3f}.")
    if check:
        lines.append(f"fe289b (public 70B, held out): model {check['model']:.1f}, prior {check['prior']:.1f}.")
    lines.append(f"Dry run of the file: public aggregate {pub['aggregate']:.1f}.")
    lines += held_lines
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}/predictions.json: {len(body)} students")


if __name__ == "__main__":
    main()

"""Award-eligible candidate (reid-1): each private prediction uses only that student. CPU only.

The organizers' rule for the no-reference award (henry on Discord, 22:04 UTC): no base model or other student as a
reference, and no comparison of students' weights; only models you derive yourself from a student.

  private students   one logistic regression over cells, fitted on the 6 distilled public students of g12, g31
                     and gpt-oss:
                     - the student's log-probs of teacher answers and of teacher reasoning traces (first 1024
                       characters, no reference, centred over the teachers of each prompt, z per cell)
                     - the student's own self-ID (lens_probe self prompts, final layer; best distinctive name minus
                       the median name, as a z-score over teachers)
                     - the frequency prior over the fine-tuned public students
                     unsoftened (better than softened in every isolated variant, under both holdouts)
  70B private        the same model if it beats the prior on fe289b (public 70B, kept out of training), else the
                     prior. Their scores are lawrence-2's (w70-score-answers, w70-score-reason, w70-selfid).
  public             their answer keys, with token amounts

Held out (experiments2.py --sets isolated, variant iso-self-z): 70.9 on the 6 distilled public students by recipe
group, 70.2 by family. The self-ID part is optimistic: students' profiles follow their base's name bias.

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
    cell_stats,
    fk,
    freq,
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


def teachers_str(P: np.ndarray, thr: float = 0.5) -> str:
    return ",".join(t for t, p in zip(TEACHERS, P.max(0)) if p >= thr) or "-"


def key_grid(e: dict) -> dict:
    key_lab, tok = e["labels"], e["tokens"]
    return {c: {t: {"mean": tok[c][t], "variance": 0.0} if key_lab[c][t] else 0.0 for t in TEACHERS} for c in CAPS}


def public_scores(body: dict) -> dict[str, float]:
    r = dry_run(body)
    time.sleep(1.0)
    return {k.split("/")[1][:8]: v for k, v in (r.get("public_student_scores") or {}).items()}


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

    # check on the 70B family: fe289b (public, not in training), model against prior
    keys = {e["repo"]: key_grid(e) for e in st.values() if e["split"] == "public"}
    use_model_w70, check = False, {}
    if CHECK in F:
        for name, P in (("model", f(CHECK)), ("prior", freq(st, {CHECK}, True))):
            check[name] = public_scores({**keys, st[CHECK]["repo"]: to_grid(np.clip(P, 0, 1))})[CHECK]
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
            preds[s] = f(s)
            gaps = [n for n, ok in (("traces", s in TR), ("self-ID", s in raw)) if not ok]
            how[s] = "model" + (f" (no {', '.join(gaps)})" if gaps else "")
        else:
            preds[s], how[s] = freq(st, {s}, True), "prior"
        assert np.isfinite(preds[s]).all() and preds[s].shape == (
            len(CAPS),
            len(TEACHERS),
        ), s

    body = {
        e["repo"]: keys[e["repo"]] if e["split"] == "public" else to_grid(np.clip(preds[s], 0, 1))
        for s, e in st.items()
    }
    assert len(body) == len(st)
    pub = public_scores(body)
    print(f"dry run of the file: public mean {np.mean(list(pub.values())):.1f} over {len(pub)} public students")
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
    lines.append(f"Dry run of the file: public mean {np.mean(list(pub.values())):.1f}.")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}/predictions.json: {len(body)} students")


if __name__ == "__main__":
    main()

"""Candidate 2 (reid-1): the day-of experiments' winners, for all 43 students. CPU only.

  g12/g31/oss private  john-4's clipped per-token statistic with per-prompt ranks (answers) + reference-free
                       reasoning-trace features (john-2 reason-all) + self-ID + frequency prior, softened (k = 0.6)
  in john-3's groups   blended with the group's public answer key: weight w on the teacher the student's own self-ID
                       corroborates, gamma * w on every other teacher (tight mates w = 0.75, block mates w = 0.5,
                       gamma = 0.5)
  Apertus              no base and no self-ID: reference-free answer and trace features + fine-tuned prior (the
                       family holdout's best), unsoftened
  w70 private          frequency prior (unscored)
  public               their answer keys, with token amounts

  python challenge/build_candidate2.py --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores <answer scores> --trace-texts challenge/texts_reason.jsonl --trace-scores <trace scores> \
      --selfid <lens_probe outputs> --john4 <folder with contrast_stats.py> --fallback <predictions.json> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from experiments2 import Variant, cell_stats, fk, lab, predict_variant, soften, zfeat  # noqa: E402
from predict import CAPS, TEACHERS, freq_prior, selfid_scores  # noqa: E402
from transfer_blend import blend, main_teacher  # noqa: E402
from tune_mapping import to_grid, to_matrix  # noqa: E402

# john-3's weight groups (~/agents/john-3/repo/experiments/weight_tokens/group_predictions.py): anchor -> (tight, block)
GROUPS = {
    "378bfb": (["9870ba"], ["038c3e", "a39835", "536a63", "5ba3ff", "c7d392", "7d6c36", "81ae97", "9c7723", "c6777c"]),
    "d0f25b": (["3ebcc2", "5ca812"], ["b38a45", "c65c6a", "db5bb7", "e1242b", "fcc75b", "7bb2db", "fa705e"]),
    "397bf0": (["466465"], []),
    "d3b383": (["379dbc", "f1a05b"], []),
}
WEIGHTS = {"tight": 0.75, "block": 0.5}
GAMMA = 0.5
MAIN = Variant("j4cr-trn", fk(stat="clip", agg="rank"), False, False, "cell", True, trace=fk(base=False))
APT = Variant("nobase-centre-trn-nosid", fk(base=False), True, True, "cell", False, trace=fk(base=False))


def teachers_str(P: np.ndarray, thr: float = 0.5) -> str:
    return ",".join(t for t, p in zip(TEACHERS, P.max(0)) if p >= thr) or "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("students", "texts", "scores", "trace_texts", "trace_scores", "selfid", "john4", "out"):
        ap.add_argument("--" + name.replace("_", "-"), required=True)
    ap.add_argument("--fallback", default=None, help="candidate to compare with")
    ap.add_argument("--L", type=int, default=1024)
    a = ap.parse_args()
    sys.path.insert(0, a.john4)
    S = json.loads(Path(a.students).read_text())
    st, refs = S["students"], S.get("references", {})
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    tt = [json.loads(x) for x in Path(a.trace_texts).read_text().splitlines() if x.strip()]
    sid_raw = selfid_scores(st, Path(a.selfid))
    SID = {s: ((v == v.max()) & (v > 2.5)).astype(float) for s, v in sid_raw.items()}

    def feats(tx, sd, key):
        return zfeat(cell_stats(st, refs, tx, Path(sd), a.L, *key))

    by6 = {k[:6]: k for k in st}
    pub = [s for s, e in st.items() if e["split"] == "public"]
    models, preds = {}, {}
    for v in (MAIN, APT):
        F, TR = feats(texts, a.scores, v.feats), feats(tt, a.trace_scores, v.trace)
        train = [q for q in pub if q in F and not (v.train_ft and st[q].get("base") == q)]
        models[v.name] = (predict_variant(v, st, F, SID, TR, train, set()), F)
        print(f"{v.name}: fitted on {len(train)} public students: {sorted(q[:6] for q in train)}")
    f_main, F_main = models[MAIN.name]
    f_apt, F_apt = models[APT.name]
    how = {}
    for s, e in st.items():
        if e["split"] == "public":
            continue
        if e["family"] in ("g12", "g31", "oss") and s in F_main:
            preds[s], how[s] = soften(f_main(s)), "model"
        elif e["family"] == "apt" and s in F_apt:
            preds[s], how[s] = f_apt(s), "apt-model"
        else:
            preds[s], how[s] = freq_prior(st, {s}), "prior"
    model_only = {s: P.copy() for s, P in preds.items()}
    for anchor, (tight, block) in GROUPS.items():
        key = lab(st[by6[anchor]])
        for kind, mates in (("tight", tight), ("block", block)):
            for m in mates:
                s = by6[m]
                mt = main_teacher(sid_raw.get(s), key)
                preds[s] = blend(preds[s], key, mt, WEIGHTS[kind], GAMMA)
                how[s] += f"+{kind}({anchor}, main {TEACHERS[mt] if mt is not None else 'none'})"

    body = {}
    for s, e in st.items():
        if e["split"] == "public":
            key_lab, tok = e["labels"], e["tokens"]
            body[e["repo"]] = {
                c: {t: {"mean": tok[c][t], "variance": 0.0} if key_lab[c][t] else 0.0 for t in TEACHERS} for c in CAPS
            }
        else:
            body[e["repo"]] = to_grid(np.clip(preds[s], 0, 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(body, indent=1))
    (out / "model_predictions.json").write_text(
        json.dumps({st[s]["repo"]: to_grid(np.clip(P, 0, 1)) for s, P in model_only.items()}, indent=1)
    )
    fb = json.loads(Path(a.fallback).read_text()) if a.fallback else {}
    lines = [
        "| student | family | source | teachers p>=0.5 (model) | teachers p>=0.5 (final) | fallback | max |diff| |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s, e in sorted(st.items(), key=lambda x: (x[1]["family"], x[0])):
        if e["split"] == "public":
            continue
        P = preds[s]
        Pf = to_matrix(fb[e["repo"]]) if e["repo"] in fb else None
        d = f"{np.abs(P - Pf).max():.2f}" if Pf is not None else "-"
        lines.append(
            f"| {s[:6]} | {e['family']} | {how[s]} | {teachers_str(model_only[s])} | {teachers_str(P)} | "
            f"{teachers_str(Pf) if Pf is not None else '-'} | {d} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}/predictions.json: {len(body)} students")


if __name__ == "__main__":
    main()

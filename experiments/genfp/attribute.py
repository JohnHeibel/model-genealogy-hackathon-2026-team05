"""Generation fingerprinting, step 2: which teacher does each student's writing look like?

1. Train a 9-way teacher classifier (TF-IDF char + word n-grams, logistic regression) on the
   teachers' answers in texts_sys.jsonl. Students answer without reasoning traces, so only the
   answer text is used. Probes the students answered are left out of training.
2. For each student: mean predicted teacher distribution over its answers, per capability.
3. Lift = that distribution minus its family reference's (the undistilled base: 1332faaf, f1321ca9,
   oss_base, w70_base; the family mean where there is none).
4. On public students: compare lift to the answer keys (AUC, top-1), then fit lift -> probability
   with a logistic regression, leaving each public student out in turn. Writes predictions.json
   for every student with generations, plus features.json and report.md.

    uv run --no-project --with scikit-learn --with numpy --with scipy python attribute.py \
        --texts texts_sys.jsonl --gens gens/ --students challenge/students.json --out out/
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack  # ty: ignore[import-not-found]
from sklearn.feature_extraction.text import TfidfVectorizer  # ty: ignore[import-not-found]
from sklearn.linear_model import LogisticRegression  # ty: ignore[import-not-found]
from sklearn.metrics import roc_auc_score  # ty: ignore[import-not-found]

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]


class Clf:
    def __init__(self, texts: list[str], labels: list[str]):
        self.v1 = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000
        )
        self.v2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
        X = hstack([self.v1.fit_transform(texts), self.v2.fit_transform(texts)]).tocsr()
        self.lr = LogisticRegression(C=10, max_iter=3000).fit(X, labels)
        self.order = [list(self.lr.classes_).index(t) for t in TEACHERS]

    def proba(self, texts: list[str]) -> np.ndarray:
        X = hstack([self.v1.transform(texts), self.v2.transform(texts)]).tocsr()
        return self.lr.predict_proba(X)[:, self.order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--gens", required=True)
    ap.add_argument("--students", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-reasoning", action="store_true", help="train on teacher reasoning + answer")
    ap.add_argument("--max-chars", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = json.loads(Path(a.students).read_text())
    students, refs = S["students"], S.get("references", {})

    gens: dict[str, list[dict]] = {}
    for f in sorted(Path(a.gens).glob("*.jsonl")):
        gens[f.stem] = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    probe_ids = {r["prompt_id"] for rows in gens.values() for r in rows}

    teacher_rows = [json.loads(line) for line in Path(a.texts).read_text().splitlines() if line.strip()]
    for r in teacher_rows:  # with --with-reasoning: trace + answer, cut to about a 512-token student output
        full = ((r.get("reasoning") or "") + "\n" + (r.get("resp") or "")).strip()
        r["resp"] = full[: a.max_chars] if a.with_reasoning else r.get("resp")
    train = [r for r in teacher_rows if r["prompt_id"] not in probe_ids and (r.get("resp") or "").strip()]
    clf = Clf([r["resp"] for r in train], [r["cand"] for r in train])

    # sanity: accuracy on the held-out probe prompts' teacher answers
    held = [r for r in teacher_rows if r["prompt_id"] in probe_ids and (r.get("resp") or "").strip()]
    if held:
        p = clf.proba([r["resp"] for r in held])
        acc = float(np.mean([TEACHERS[i] == r["cand"] for i, r in zip(p.argmax(1), held)]))
    else:
        acc = float("nan")

    # mean teacher distribution per capability
    dist: dict[str, np.ndarray] = {}
    for key, rows in gens.items():
        P = clf.proba([r["text"] for r in rows])
        M = np.zeros((len(CAPS), len(TEACHERS)))
        for ci, c in enumerate(CAPS):
            idx = [i for i, r in enumerate(rows) if r["domain"] == c]
            M[ci] = P[idx].mean(0) if idx else np.nan
        dist[key] = M

    def family(key: str) -> str | None:
        return (students.get(key) or refs.get(key) or {}).get("family")

    fam_members: dict[str, list[str]] = defaultdict(list)
    for k in dist:
        if k in students:
            fam_members[family(k) or ""].append(k)

    lift: dict[str, np.ndarray] = {}
    ref_used: dict[str, str] = {}
    for k in dist:
        if k not in students:
            continue
        base = students[k].get("base")
        if base and base in dist:
            ref, ref_used[k] = dist[base], base
        else:
            others = [dist[o] for o in fam_members[family(k) or ""] if o != k]
            ref = np.mean(others, 0) if others else np.zeros_like(dist[k])
            ref_used[k] = "family mean" if others else "none"
        lift[k] = dist[k] - ref

    # evaluation and calibration on public students that have labels
    def label(k: str) -> np.ndarray | None:
        lab = students[k].get("labels")
        if not lab:
            return None
        return np.array([[lab[c][t] for t in TEACHERS] for c in CAPS], float)

    pub = [k for k in lift if students[k]["split"] == "public" and label(k) is not None]

    def feats(k: str) -> np.ndarray:
        L, D = lift[k], dist[k]
        other = (L.sum(0, keepdims=True) - L) / (len(CAPS) - 1)  # same teacher, other capabilities
        return np.stack([L.ravel(), D.ravel(), np.repeat(other, 1, 0).ravel()], 1)

    ys = {k: label(k).ravel() for k in pub}  # ty: ignore[missing-union-attribute]
    all_y = np.concatenate([ys[k] for k in pub])
    all_l = np.concatenate([lift[k].ravel() for k in pub])
    auc = roc_auc_score(all_y, all_l) if 0 < all_y.sum() < len(all_y) else float("nan")

    def fit(keys: list[str]) -> LogisticRegression:
        X = np.concatenate([feats(k) for k in keys])
        y = np.concatenate([ys[k] for k in keys])
        return LogisticRegression(C=1.0, class_weight=None, max_iter=2000).fit(X, y)

    loso: dict[str, np.ndarray] = {}
    for k in pub:
        rest = [o for o in pub if o != k]
        yr = np.concatenate([ys[o] for o in rest])
        if 0 < yr.sum() < len(yr):
            loso[k] = fit(rest).predict_proba(feats(k))[:, 1].reshape(len(CAPS), len(TEACHERS))
    final = fit(pub)

    def to_pred(P: np.ndarray) -> dict:
        return {
            c: {t: round(float(P[ci, ti]), 4) for ti, t in enumerate(TEACHERS) if P[ci, ti] >= 0.01}
            for ci, c in enumerate(CAPS)
        }

    import re

    models_py = Path(__file__).resolve().parents[2] / "src" / "genealogy" / "models.py"
    full_ids = re.findall(r'"([0-9a-f]{32})",\s*\n\s*"[0-9a-f]{40}"', models_py.read_text())

    def sub_id(k: str) -> str:
        return "henryac/" + next(f for f in full_ids if f.startswith(k))

    preds = {}
    for k in lift:
        P = final.predict_proba(feats(k))[:, 1].reshape(len(CAPS), len(TEACHERS))
        if ref_used[k] == k:
            P[:] = 0
        preds[sub_id(k)] = to_pred(P)
    loso_preds = {sub_id(k): to_pred(P) for k, P in loso.items()}

    (out / "features.json").write_text(
        json.dumps(
            {
                k: {
                    "dist": dist[k].round(4).tolist(),
                    "lift": lift.get(k, dist[k] * 0).round(4).tolist(),
                    "ref": ref_used.get(k),
                }
                for k in dist
            }
        )
    )
    (out / "loso_predictions.json").write_text(json.dumps(loso_preds, indent=1))
    (out / "predictions_by_key.json").write_text(json.dumps(preds, indent=1))

    lines = [
        f"teacher classifier accuracy on the probe prompts' teacher answers: {acc:.3f} (chance 0.111)",
        f"AUC of lift vs label over public cells: {auc:.3f}",
        "",
    ]
    for k in pub:
        L = lift[k]
        lines.append(f"## {k} (ref {ref_used[k]})")
        lab = label(k)
        for ci, c in enumerate(CAPS):
            top = np.argsort(-L[ci])[:3]
            truth = [TEACHERS[i] for i in np.flatnonzero(lab[ci])]  # ty: ignore[not-subscriptable]
            lines.append(
                f"  {c:9s} truth {truth!s:28s} top lift: " + ", ".join(f"{TEACHERS[i]} {L[ci, i]:+.3f}" for i in top)
            )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

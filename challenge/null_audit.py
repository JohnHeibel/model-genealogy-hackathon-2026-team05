"""Six null-check experiments on challenge/scores/ (8 active teachers, excluding llama405).

  uv run --locked --with scikit-learn python challenge/null_audit.py \
      --students challenge/students.json --texts challenge/texts_sys.jsonl \
      --scores challenge/scores --out challenge/out

Writes:
  <out>/null_audit.md   (concise report)
  <out>/null_audit.json (raw tables and metrics)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
LOTO_TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick"]
FAMILIES_ORDER = ["g12", "g31", "oss", "apt", "w70"]


def prefix_score(lp: np.ndarray, ends: np.ndarray, L: int) -> float:
    if len(lp) == 0:
        return np.nan
    ends = np.maximum.accumulate(ends)
    target = min(L, int(ends[-1]))
    k = min(int(np.searchsorted(ends, target)), len(ends) - 1)
    return float(lp[: k + 1].sum() / max(int(ends[k]), 1))


def load_scores(path: Path, L: int) -> dict[str, float]:
    z = np.load(path)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    return {str(u): prefix_score(lp[off[i] : off[i + 1]], ends[off[i] : off[i + 1]], L) for i, u in enumerate(uid)}


def load_active_texts(path: Path, channel: str | None) -> list[dict]:
    active = set(TEACHERS)
    texts = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [t for t in texts if t.get("cand") in active and (channel is None or t.get("channel", "answer") == channel)]


def labels_matrix(entry: dict) -> np.ndarray | None:
    if "labels" not in entry:
        return None
    return np.array([[entry["labels"][c][t] for t in TEACHERS] for c in CAPS], dtype=float)


def compute_features(
    students: dict,
    refs: dict,
    texts: list[dict],
    scores_dir: Path,
    L: int,
    apt_ref_mode: str = "mean",
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute per-student raw X, uncentered D = x_s - x_ref, and teacher-centered m, se, z, n.

    apt_ref_mode controls how families without a scored base (e.g. apt) compute x_ref:
      "mean"   -> nanmean over scored family peers (predict.py default)
      "median" -> nanmedian over scored family peers
      "p25"    -> 25th percentile over scored family peers
    """
    uids = [t["uid"] for t in texts]
    X: dict[str, np.ndarray] = {}
    for key in list(students) + list(refs):
        f = scores_dir / f"{key}.npz"
        if f.exists():
            sc = load_scores(f, L)
            X[key] = np.array([sc.get(u, np.nan) for u in uids], dtype=float)

    cap_i = np.array([CAPS.index(t["domain"]) for t in texts])
    t_i = np.array([TEACHERS.index(t["cand"]) for t in texts])
    p_ids = [t["prompt_id"] for t in texts]
    by_p: dict[str, list[int]] = {}
    for i, p in enumerate(p_ids):
        by_p.setdefault(p, []).append(i)

    fam_members: dict[str, list[str]] = {}
    for s, e in students.items():
        fam_members.setdefault(e["family"], []).append(s)

    D: dict[str, np.ndarray] = {}
    for s, e in students.items():
        if s not in X:
            continue
        base = e.get("base")
        if base and base in X:
            D[s] = X[s] - X[base]
        else:
            peers = [p for p in fam_members[e["family"]] if p in X]
            if len(peers) > 1:
                stack = np.stack([X[p] for p in peers], axis=0)
                if apt_ref_mode == "median":
                    ref_vec = np.nanmedian(stack, axis=0)
                elif apt_ref_mode == "p25":
                    ref_vec = np.nanpercentile(stack, 25, axis=0)
                else:
                    ref_vec = np.nanmean(stack, axis=0)
                D[s] = X[s] - ref_vec
            else:
                D[s] = np.full(len(uids), np.nan)

    F: dict[str, dict[str, Any]] = {}
    for s, d in D.items():
        base = students[s].get("base")
        delta = np.full(len(uids), np.nan)
        for idx in by_p.values():
            v = d[idx]
            if np.isfinite(v).sum() >= 2:
                delta[idx] = v - np.nanmean(v)
        m = np.full((len(CAPS), len(TEACHERS)), np.nan)
        se = np.full_like(m, np.nan)
        n = np.zeros_like(m, dtype=int)
        for c in range(len(CAPS)):
            for t in range(len(TEACHERS)):
                v = delta[(cap_i == c) & (t_i == t)]
                v = v[np.isfinite(v)]
                n[c, t] = len(v)
                if len(v) >= 3:
                    m[c, t] = float(v.mean())
                    se[c, t] = float(v.std(ddof=1) / np.sqrt(len(v)))
        z_raw = np.where(np.isfinite(se) & (se > 0), m / se, 0.0)
        z_raw = np.nan_to_num(z_raw, nan=0.0)
        is_base = bool(base and base == s)
        z_masked = np.zeros_like(z_raw) if is_base else z_raw.copy()
        F[s] = dict(m=m, se=se, n=n, z=z_masked, z_unmasked=z_raw, is_base=is_base)
    return F, D, X


def _stats(arr: np.ndarray) -> dict[str, float | int | None]:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return dict(n=0, mean=None, median=None, std=None, mad=None, max=None, frac_gt2=None)
    med = float(np.median(v))
    return dict(
        n=int(len(v)),
        mean=float(np.mean(v)),
        median=med,
        std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        mad=float(np.median(np.abs(v - med))),
        max=float(np.max(v)),
        frac_gt2=float(np.mean(v > 2.0)),
    )


def _fmt(v: float | None, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}"


def exp1_public_negative_null(F: dict[str, dict], students: dict, Y: dict[str, np.ndarray]) -> dict[str, Any]:
    pub = sorted(Y)
    pub_nonbase = [s for s in pub if not F[s]["is_base"]]

    def _run(subset: list[str]) -> dict[str, Any]:
        by_teacher: dict[str, Any] = {}
        by_cap_teacher: dict[str, dict[str, Any]] = {c: {} for c in CAPS}
        flagged_teachers: list[dict[str, Any]] = []
        flagged_cells: list[dict[str, Any]] = []

        for ti, t in enumerate(TEACHERS):
            ms_all, zs_all = [], []
            for ci, c in enumerate(CAPS):
                ms, zs = [], []
                for s in subset:
                    if Y[s][ci, ti] == 0:
                        ms.append(F[s]["m"][ci, ti])
                        zs.append(F[s]["z"][ci, ti])
                ms_arr, zs_arr = np.array(ms, float), np.array(zs, float)
                ms_all.extend(ms)
                zs_all.extend(zs)
                st_m, st_z = _stats(ms_arr), _stats(zs_arr)
                by_cap_teacher[c][t] = dict(m=st_m, z=st_z)
                if st_z["mean"] is not None and (abs(st_z["mean"]) > 0.5 or (st_z["std"] or 0.0) > 1.5):
                    flagged_cells.append(
                        dict(capability=c, teacher=t, mean_z=st_z["mean"], std_z=st_z["std"], max_z=st_z["max"])
                    )
            st_m_all = _stats(np.array(ms_all, float))
            st_z_all = _stats(np.array(zs_all, float))
            by_teacher[t] = dict(m=st_m_all, z=st_z_all)
            if st_z_all["mean"] is not None and (abs(st_z_all["mean"]) > 0.5 or (st_z_all["std"] or 0.0) > 1.5):
                flagged_teachers.append(
                    dict(teacher=t, mean_z=st_z_all["mean"], std_z=st_z_all["std"], max_z=st_z_all["max"])
                )
        return dict(
            n_students=len(subset),
            by_teacher=by_teacher,
            by_cap_teacher=by_cap_teacher,
            flagged_teachers=flagged_teachers,
            flagged_cells=flagged_cells,
        )

    return dict(all_public=_run(pub), nonbase_public=_run(pub_nonbase))


def exp2_cousin_leakage(F: dict[str, dict], Y: dict[str, np.ndarray]) -> dict[str, Any]:
    pub = sorted(Y)
    pub_nonbase = [s for s in pub if not F[s]["is_base"]]

    # Flatten (s, c) cells for public students
    M_pub = np.concatenate([F[s]["m"] for s in pub], axis=0)  # [N_cells, T]
    Z_pub = np.concatenate([F[s]["z"] for s in pub], axis=0)
    Y_pub = np.concatenate([Y[s] for s in pub], axis=0)

    M_nb = np.concatenate([F[s]["m"] for s in pub_nonbase], axis=0) if pub_nonbase else np.zeros((0, len(TEACHERS)))
    Z_nb = np.concatenate([F[s]["z"] for s in pub_nonbase], axis=0) if pub_nonbase else np.zeros((0, len(TEACHERS)))
    Y_nb = np.concatenate([Y[s] for s in pub_nonbase], axis=0) if pub_nonbase else np.zeros((0, len(TEACHERS)))

    Z_all = np.concatenate([F[s]["z"] for s in sorted(F)], axis=0)

    ti_large = TEACHERS.index("large")
    ti_large3 = TEACHERS.index("large3")

    def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
            return None
        return float(np.corrcoef(a[ok], b[ok])[0, 1])

    def _large_to_large3(M_mat, Z_mat, Y_mat):
        pos = Y_mat[:, ti_large] == 1
        neg = Y_mat[:, ti_large] == 0
        m_pos, m_neg = _stats(M_mat[pos, ti_large3]), _stats(M_mat[neg, ti_large3])
        z_pos, z_neg = _stats(Z_mat[pos, ti_large3]), _stats(Z_mat[neg, ti_large3])
        return dict(
            m_y_large_1=m_pos,
            m_y_large_0=m_neg,
            m_diff=None if (m_pos["mean"] is None or m_neg["mean"] is None) else m_pos["mean"] - m_neg["mean"],
            z_y_large_1=z_pos,
            z_y_large_0=z_neg,
            z_diff=None if (z_pos["mean"] is None or z_neg["mean"] is None) else z_pos["mean"] - z_neg["mean"],
            corr_z_large_large3=_corr(Z_mat[:, ti_large], Z_mat[:, ti_large3]),
            corr_m_large_large3=_corr(M_mat[:, ti_large], M_mat[:, ti_large3]),
        )

    def _crosstalk(Z_mat, Y_mat, exclude_true_false: bool):
        mat: dict[str, dict[str, float | None]] = {}
        flagged = []
        for i, t_true in enumerate(TEACHERS):
            mat[t_true] = {}
            for j, t_false in enumerate(TEACHERS):
                mask_valid = np.ones(len(Y_mat), dtype=bool)
                if exclude_true_false and i != j:
                    mask_valid = Y_mat[:, j] == 0
                pos = (Y_mat[:, i] == 1) & mask_valid
                neg = (Y_mat[:, i] == 0) & mask_valid
                if pos.sum() == 0 or neg.sum() == 0:
                    mat[t_true][t_false] = None
                    continue
                diff = float(np.nanmean(Z_mat[pos, j]) - np.nanmean(Z_mat[neg, j]))
                mat[t_true][t_false] = diff
                if i != j and np.isfinite(diff) and diff > 0.5:
                    flagged.append(
                        dict(
                            t_true=t_true,
                            t_false=t_false,
                            leakage_z=diff,
                            n_pos=int(pos.sum()),
                            n_neg=int(neg.sum()),
                        )
                    )
        flagged.sort(key=lambda r: -cast(float, r["leakage_z"]))
        return dict(matrix=mat, flagged=flagged)

    return dict(
        large_to_large3_all_public=_large_to_large3(M_pub, Z_pub, Y_pub),
        large_to_large3_nonbase_public=_large_to_large3(M_nb, Z_nb, Y_nb),
        corr_z_large_large3_all_students=_corr(Z_all[:, ti_large], Z_all[:, ti_large3]),
        crosstalk_all_public=_crosstalk(Z_pub, Y_pub, exclude_true_false=False),
        crosstalk_clean_tn_public=_crosstalk(Z_pub, Y_pub, exclude_true_false=True),
    )


def compute_z_pop(
    F: dict[str, dict], students: dict, within_family: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute robust population z-scores:
    med = median(m)
    sigma_low = sqrt(mean((m[m <= med] - med)^2))
    z_pop = (m - med) / sigma_low
    """
    scored = sorted(F)
    z_pop: dict[str, np.ndarray] = {s: np.zeros((len(CAPS), len(TEACHERS))) for s in scored}
    meta: dict[str, Any] = {}

    # Precompute global med & sigma_low as fallback for tiny families
    global_med = np.full((len(CAPS), len(TEACHERS)), np.nan)
    global_sig = np.full((len(CAPS), len(TEACHERS)), np.nan)
    for ci in range(len(CAPS)):
        for ti in range(len(TEACHERS)):
            vals = np.array([F[s]["m"][ci, ti] for s in scored], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                med = float(np.median(vals))
                low = vals[vals <= med]
                sig = float(np.sqrt(np.mean((low - med) ** 2))) if len(low) > 0 else 0.0
                global_med[ci, ti] = med
                global_sig[ci, ti] = sig

    if not within_family:
        for ci, c in enumerate(CAPS):
            meta[c] = {}
            for ti, t in enumerate(TEACHERS):
                med = global_med[ci, ti]
                sig = global_sig[ci, ti]
                meta[c][t] = dict(
                    med=None if not np.isfinite(med) else float(med),
                    sigma_low=None if not np.isfinite(sig) else float(sig),
                )
                for s in scored:
                    m_val = F[s]["m"][ci, ti]
                    if np.isfinite(m_val) and np.isfinite(sig) and sig > 1e-12:
                        z_pop[s][ci, ti] = (m_val - med) / sig
                    else:
                        z_pop[s][ci, ti] = 0.0
        return z_pop, meta

    # Within-family z_pop
    by_fam: dict[str, list[str]] = {}
    for s in scored:
        by_fam.setdefault(students[s]["family"], []).append(s)

    fallbacks: list[str] = []
    for fam, members in sorted(by_fam.items()):
        meta[fam] = {}
        for ci, c in enumerate(CAPS):
            meta[fam][c] = {}
            for ti, t in enumerate(TEACHERS):
                vals = np.array([F[s]["m"][ci, ti] for s in members], dtype=float)
                vals = vals[np.isfinite(vals)]
                used_fallback = False
                if len(vals) >= 3:
                    med = float(np.median(vals))
                    low = vals[vals <= med]
                    sig = float(np.sqrt(np.mean((low - med) ** 2))) if len(low) > 0 else 0.0
                    if sig <= 1e-12:
                        sig = float(global_sig[ci, ti]) if np.isfinite(global_sig[ci, ti]) else 0.0
                        used_fallback = True
                else:
                    med = float(global_med[ci, ti]) if np.isfinite(global_med[ci, ti]) else 0.0
                    sig = float(global_sig[ci, ti]) if np.isfinite(global_sig[ci, ti]) else 0.0
                    used_fallback = True
                if used_fallback and fam not in fallbacks:
                    fallbacks.append(fam)
                meta[fam][c][t] = dict(
                    n=int(len(vals)),
                    med=float(med),
                    sigma_low=float(sig),
                    fallback=used_fallback,
                )
                for s in members:
                    m_val = F[s]["m"][ci, ti]
                    if np.isfinite(m_val) and sig > 1e-12:
                        z_pop[s][ci, ti] = (m_val - med) / sig
                    else:
                        z_pop[s][ci, ti] = 0.0
    meta["_fallback_families"] = fallbacks
    return z_pop, meta


def exp3_population_tail_scan(
    F: dict[str, dict], students: dict, Y: dict[str, np.ndarray], z_pop: dict[str, np.ndarray], z_pop_meta: dict
) -> dict[str, Any]:
    scored = sorted(F)
    summary: dict[str, dict[str, Any]] = {c: {} for c in CAPS}
    top8_focus: dict[str, dict[str, list[dict[str, Any]]]] = {t: {} for t in ("large3", "nemotron")}

    for ci, c in enumerate(CAPS):
        for ti, t in enumerate(TEACHERS):
            entries = []
            for s in scored:
                zp = float(z_pop[s][ci, ti])
                entries.append(
                    dict(
                        student=s,
                        split=students[s]["split"],
                        family=students[s]["family"],
                        z_pop=zp,
                        z=float(F[s]["z"][ci, ti]),
                        m=None if not np.isfinite(F[s]["m"][ci, ti]) else float(F[s]["m"][ci, ti]),
                        label=None if s not in Y else int(Y[s][ci, ti]),
                    )
                )
            entries.sort(key=lambda r: -cast(float, r["z_pop"]))
            zps = np.array([e["z_pop"] for e in entries], dtype=float)
            max1 = float(zps[0]) if len(zps) >= 1 else None
            max2 = float(zps[1]) if len(zps) >= 2 else None
            summary[c][t] = dict(
                med=z_pop_meta[c][t]["med"],
                sigma_low=z_pop_meta[c][t]["sigma_low"],
                max_z_pop=max1,
                second_z_pop=max2,
                gap_1_2=None if (max1 is None or max2 is None) else max1 - max2,
                n_gt3=int((zps > 3.0).sum()),
                n_gt5=int((zps > 5.0).sum()),
                top_student=entries[0]["student"] if entries else None,
                top_split=entries[0]["split"] if entries else None,
                top_family=entries[0]["family"] if entries else None,
            )
            if t in top8_focus:
                top8_focus[t][c] = entries[:8]

    return dict(n_scored=len(scored), summary=summary, focus_top8=top8_focus)


def _cell_2feat(V: dict[str, np.ndarray], F: dict[str, dict]) -> dict[str, np.ndarray]:
    """[C, T, 2] matching predict.py's cell_features (in-cap value + mean of other 3 caps; bases zeroed)."""
    out = {}
    for s, mat in V.items():
        v = np.zeros_like(mat) if F[s]["is_base"] else np.nan_to_num(mat, nan=0.0)
        other = np.stack([(v.sum(0) - v[c]) / (len(CAPS) - 1) for c in range(len(CAPS))])
        out[s] = np.stack([v, other], axis=-1)
    return out


def _eval_metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float | int | None]:
    from sklearn.metrics import roc_auc_score  # type: ignore

    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    return dict(
        n=int(len(y)),
        pos=int(y.sum()),
        auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))),
    )


def exp4_loto_simulation(
    F: dict[str, dict],
    Y: dict[str, np.ndarray],
    z_pop: dict[str, np.ndarray],
    z_pop_fam: dict[str, np.ndarray],
    C: float,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression  # type: ignore

    pub = sorted(Y)

    # (a) raw predict.py z
    V_raw = {s: F[s]["z"].copy() for s in pub}

    # (b) public-negative standardized: per-teacher (and also per-(cap, teacher) variant)
    V_pubneg_t = {s: np.zeros((len(CAPS), len(TEACHERS))) for s in pub}
    V_pubneg_ct = {s: np.zeros((len(CAPS), len(TEACHERS))) for s in pub}
    for ti in range(len(TEACHERS)):
        vals_t = np.array(
            [F[s]["z"][ci, ti] for s in pub for ci in range(len(CAPS)) if Y[s][ci, ti] == 0],
            dtype=float,
        )
        mu_t = float(np.mean(vals_t)) if len(vals_t) else 0.0
        sd_t = float(np.std(vals_t, ddof=1)) if len(vals_t) > 1 else 1.0
        if sd_t <= 1e-12:
            sd_t = 1.0
        for ci in range(len(CAPS)):
            vals_ct = np.array([F[s]["z"][ci, ti] for s in pub if Y[s][ci, ti] == 0], dtype=float)
            mu_ct = float(np.mean(vals_ct)) if len(vals_ct) else 0.0
            sd_ct = float(np.std(vals_ct, ddof=1)) if len(vals_ct) > 1 else 1.0
            if sd_ct <= 1e-12:
                sd_ct = 1.0
            for s in pub:
                V_pubneg_t[s][ci, ti] = (F[s]["z"][ci, ti] - mu_t) / sd_t
                V_pubneg_ct[s][ci, ti] = (F[s]["z"][ci, ti] - mu_ct) / sd_ct

    # (c) population robust-standardized z_pop
    V_zpop = {s: z_pop[s].copy() for s in pub}

    # (d) within-family z_pop
    V_zpop_fam = {s: z_pop_fam[s].copy() for s in pub}

    variants = {
        "a_raw_z": V_raw,
        "b_pubneg_teacher": V_pubneg_t,
        "b2_pubneg_cap_teacher": V_pubneg_ct,
        "c_z_pop": V_zpop,
        "d_within_family_z_pop": V_zpop_fam,
    }

    results: dict[str, Any] = {}
    for name, V in variants.items():
        CF = _cell_2feat(V, F)
        per_teacher: dict[str, Any] = {}
        all_p, all_y = [], []
        for t_hold in LOTO_TEACHERS:
            ti_hold = TEACHERS.index(t_hold)
            train_tis = [TEACHERS.index(t) for t in LOTO_TEACHERS if t != t_hold]

            Xtr = np.concatenate([CF[s][:, train_tis, :].reshape(-1, 2) for s in pub], axis=0)
            ytr = np.concatenate([Y[s][:, train_tis].reshape(-1) for s in pub], axis=0)
            Xte = np.concatenate([CF[s][:, ti_hold, :].reshape(-1, 2) for s in pub], axis=0)
            yte = np.concatenate([Y[s][:, ti_hold].reshape(-1) for s in pub], axis=0)

            clf = LogisticRegression(C=C, max_iter=1000).fit(Xtr, ytr)
            p = clf.predict_proba(Xte)[:, 1]
            per_teacher[t_hold] = _eval_metrics(p, yte)
            all_p.append(p)
            all_y.append(yte)

        pooled = _eval_metrics(np.concatenate(all_p), np.concatenate(all_y))
        aucs = [r["auc"] for r in per_teacher.values() if r["auc"] is not None]
        briers = [r["brier"] for r in per_teacher.values() if r["brier"] is not None]
        lls = [r["logloss"] for r in per_teacher.values() if r["logloss"] is not None]
        results[name] = dict(
            pooled=pooled,
            macro=dict(
                auc=float(np.mean(aucs)) if aucs else None,
                brier=float(np.mean(briers)) if briers else None,
                logloss=float(np.mean(lls)) if lls else None,
            ),
            per_teacher=per_teacher,
        )
    return results


def _med_iqr(vals: np.ndarray) -> dict[str, float | int | None]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return dict(n=0, median=None, iqr=None, q25=None, q75=None, mean=None, std=None, max=None)
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return dict(
        n=int(len(v)),
        median=float(med),
        iqr=float(q75 - q25),
        q25=float(q25),
        q75=float(q75),
        mean=float(np.mean(v)),
        std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        max=float(np.max(v)),
    )


def exp5_family_alignment(
    F_mean: dict[str, dict],
    students: dict,
    refs: dict,
    texts: list[dict],
    scores_dir: Path,
    L: int,
    Y: dict[str, np.ndarray],
) -> dict[str, Any]:
    scored = sorted(F_mean)
    families = [f for f in FAMILIES_ORDER if any(students[s]["family"] == f for s in scored)]
    for s in scored:
        if students[s]["family"] not in families:
            families.append(students[s]["family"])

    def _fam_table(F_dict: dict[str, dict], pub_neg_only: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for fam in families:
            members = [s for s in scored if students[s]["family"] == fam]
            if pub_neg_only:
                members = [s for s in members if s in Y]
            if not members:
                continue
            out[fam] = dict(n_students=len(members), by_teacher={}, overall={})
            all_m, all_z = [], []
            for ti, t in enumerate(TEACHERS):
                ms, zs = [], []
                for s in members:
                    for ci in range(len(CAPS)):
                        if pub_neg_only and Y[s][ci, ti] != 0:
                            continue
                        ms.append(F_dict[s]["m"][ci, ti])
                        zs.append(F_dict[s]["z"][ci, ti])
                all_m.extend(ms)
                all_z.extend(zs)
                out[fam]["by_teacher"][t] = dict(
                    m=_med_iqr(np.array(ms, float)),
                    z=_med_iqr(np.array(zs, float)),
                )
            out[fam]["overall"] = dict(
                m=_med_iqr(np.array(all_m, float)),
                z=_med_iqr(np.array(all_z, float)),
            )
        return out

    # Test apt reference modes: mean (baseline), p25, median
    apt_modes: dict[str, Any] = {}
    for mode in ("mean", "p25", "median"):
        F_mode = (
            F_mean if mode == "mean" else compute_features(students, refs, texts, scores_dir, L, apt_ref_mode=mode)[0]
        )
        apt_members = [s for s in sorted(F_mode) if students[s]["family"] == "apt"]
        if not apt_members:
            apt_modes[mode] = dict(n_students=0)
            continue
        all_m = np.concatenate([F_mode[s]["m"].reshape(-1) for s in apt_members])
        all_z = np.concatenate([F_mode[s]["z"].reshape(-1) for s in apt_members])
        by_t = {}
        for ti, t in enumerate(TEACHERS):
            ms = np.array([F_mode[s]["m"][ci, ti] for s in apt_members for ci in range(len(CAPS))], float)
            zs = np.array([F_mode[s]["z"][ci, ti] for s in apt_members for ci in range(len(CAPS))], float)
            by_t[t] = dict(m=_med_iqr(ms), z=_med_iqr(zs))
        top_cells = []
        for s in apt_members:
            for ci, c in enumerate(CAPS):
                for ti, t in enumerate(TEACHERS):
                    top_cells.append(
                        dict(
                            student=s,
                            capability=c,
                            teacher=t,
                            m=None if not np.isfinite(F_mode[s]["m"][ci, ti]) else float(F_mode[s]["m"][ci, ti]),
                            z=float(F_mode[s]["z"][ci, ti]),
                        )
                    )
        top_cells.sort(key=lambda r: -cast(float, r["z"]))
        apt_modes[mode] = dict(
            n_students=len(apt_members),
            overall=dict(m=_med_iqr(all_m), z=_med_iqr(all_z)),
            by_teacher=by_t,
            top10_cells=top_cells[:10],
        )

    return dict(
        all_students=_fam_table(F_mean, pub_neg_only=False),
        public_negatives=_fam_table(F_mean, pub_neg_only=True),
        apt_reference_comparison=apt_modes,
    )


def exp6_untouched_base_floor(
    F: dict[str, dict], D: dict[str, np.ndarray], students: dict, Y: dict[str, np.ndarray]
) -> dict[str, Any]:
    rows = []
    for s in sorted(F):
        d = D[s]
        df = d[np.isfinite(d)]
        z_unm = F[s]["z_unmasked"]
        zf = z_unm[np.isfinite(z_unm)]
        e = students[s]
        n_pos = int(Y[s].sum()) if s in Y else None
        tok_total = float(sum(e["tokens"][c][t] for c in CAPS for t in TEACHERS)) if "tokens" in e else None
        rows.append(
            dict(
                student=s,
                split=e["split"],
                family=e["family"],
                base=e.get("base"),
                is_base=F[s]["is_base"],
                n_pos=n_pos,
                total_tokens_M=tok_total,
                n_texts=int(len(df)),
                l2_d=float(np.linalg.norm(df)) if len(df) else None,
                rms_d=float(np.sqrt(np.mean(df**2))) if len(df) else None,
                max_abs_d=float(np.max(np.abs(df))) if len(df) else None,
                mean_d=float(np.mean(df)) if len(df) else None,
                std_d=float(np.std(df, ddof=1)) if len(df) > 1 else 0.0,
                max_z=float(np.max(zf)) if len(zf) else None,
                max_abs_z=float(np.max(np.abs(zf))) if len(zf) else None,
                rms_z=float(np.sqrt(np.mean(zf**2))) if len(zf) else None,
            )
        )

    rows.sort(key=lambda r: (r["rms_d"] is None, r["rms_d"] if r["rms_d"] is not None else 1e9))

    fc7 = next((r for r in rows if r["student"] == "fc7a68f0"), None)
    fc7_rms = fc7["rms_d"] if fc7 and fc7["rms_d"] is not None else None
    fc7_max_z = fc7["max_z"] if fc7 and fc7["max_z"] is not None else None

    # Flag private students with rms_d < 0.5 * fc7a68f0's rms_d (or < 1e-3 if fc7 not present)
    rms_thr = (0.5 * cast(float, fc7_rms)) if fc7_rms is not None else 1e-3
    suspect_private = [
        r
        for r in rows
        if r["split"] == "private"
        and r["rms_d"] is not None
        and (cast(float, r["rms_d"]) < rms_thr or (r["max_z"] is not None and cast(float, r["max_z"]) < 2.5))
    ]
    return dict(
        fc7a68f0_rms_d=fc7_rms,
        fc7a68f0_max_z=fc7_max_z,
        rms_threshold=rms_thr,
        all_students_sorted=rows,
        suspect_untouched_private=suspect_private,
    )


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = report["meta"]
    lines.append("# Null Audit Report (8 Active Teachers, Excluding `llama405`)")
    lines.append("")
    lines.append(
        f"- Scored students: **{meta['n_scored']}** "
        f"({meta['n_public_scored']} public, {meta['n_private_scored']} private)"
    )
    lines.append(f"- Active texts: **{meta['n_texts']}** (L={meta['L']}, C={meta['C']})")
    lines.append(f"- Active teachers: `{', '.join(TEACHERS)}`")
    lines.append("")

    # --- Exp 1 ---
    e1 = report["exp1_public_negative_null"]
    lines.append("## 1. Public-Negative Null Audit (Teacher x Capability)")
    lines.append("")
    lines.append("### By Teacher (all scored public `y == 0`)")
    lines.append("")
    lines.append("| teacher | n | mean(m) | std(m) | mean(z) | med(z) | std(z) | MAD(z) | max(z) | frac(z>2) | flag |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for t in TEACHERS:
        row = e1["all_public"]["by_teacher"][t]
        sm, sz = row["m"], row["z"]
        flag = ""
        if sz["mean"] is not None and abs(sz["mean"]) > 0.5:
            flag += "MEAN "
        if sz["std"] is not None and sz["std"] > 1.5:
            flag += "STD"
        lines.append(
            f"| {t} | {sz['n']} | {_fmt(sm['mean'], 4)} | {_fmt(sm['std'], 4)} | "
            f"{_fmt(sz['mean'])} | {_fmt(sz['median'])} | {_fmt(sz['std'])} | {_fmt(sz['mad'])} | "
            f"{_fmt(sz['max'])} | {_fmt(sz['frac_gt2'])} | {flag.strip() or 'ok'} |"
        )
    lines.append("")
    lines.append("### By Teacher (non-base public `y == 0` only)")
    lines.append("")
    lines.append("| teacher | n | mean(z) | med(z) | std(z) | MAD(z) | max(z) | frac(z>2) | flag |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for t in TEACHERS:
        sz = e1["nonbase_public"]["by_teacher"][t]["z"]
        flag = ""
        if sz["mean"] is not None and abs(sz["mean"]) > 0.5:
            flag += "MEAN "
        if sz["std"] is not None and sz["std"] > 1.5:
            flag += "STD"
        lines.append(
            f"| {t} | {sz['n']} | {_fmt(sz['mean'])} | {_fmt(sz['median'])} | {_fmt(sz['std'])} | "
            f"{_fmt(sz['mad'])} | {_fmt(sz['max'])} | {_fmt(sz['frac_gt2'])} | {flag.strip() or 'ok'} |"
        )
    lines.append("")
    lines.append("### `large3` & `nemotron` by Capability (all scored public `y == 0`)")
    lines.append("")
    lines.append("| teacher | cap | n | mean(m) | mean(z) | med(z) | std(z) | MAD(z) | max(z) | frac(z>2) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for t in ("large3", "nemotron"):
        for c in CAPS:
            row = e1["all_public"]["by_cap_teacher"][c][t]
            sm, sz = row["m"], row["z"]
            lines.append(
                f"| {t} | {c} | {sz['n']} | {_fmt(sm['mean'], 4)} | {_fmt(sz['mean'])} | {_fmt(sz['median'])} | "
                f"{_fmt(sz['std'])} | {_fmt(sz['mad'])} | {_fmt(sz['max'])} | {_fmt(sz['frac_gt2'])} |"
            )
    lines.append("")
    if e1["all_public"]["flagged_cells"]:
        lines.append(
            f"Flagged `(cap, teacher)` cells (all public, `|mean(z)|>0.5` or `std(z)>1.5`): "
            f"**{len(e1['all_public']['flagged_cells'])}**"
        )
        lines.append("")

    # --- Exp 2 ---
    e2 = report["exp2_cousin_leakage"]
    l3_all = e2["large_to_large3_all_public"]
    l3_nb = e2["large_to_large3_nonbase_public"]
    lines.append("## 2. Cousin-Leakage Matrix (`large` -> `large3` and Full 8x8)")
    lines.append("")
    lines.append("### `large` -> `large3`")
    lines.append("")
    lines.append(
        f"- All public cells: `m(large3)` when `y[large]=1` = **{_fmt(l3_all['m_y_large_1']['mean'], 4)}** "
        f"(n={l3_all['m_y_large_1']['n']}) vs `y[large]=0` = **{_fmt(l3_all['m_y_large_0']['mean'], 4)}** "
        f"(n={l3_all['m_y_large_0']['n']}), diff = **{_fmt(l3_all['m_diff'], 4)}**"
    )
    lines.append(
        f"- All public cells: `z(large3)` when `y[large]=1` = **{_fmt(l3_all['z_y_large_1']['mean'])}** "
        f"vs `y[large]=0` = **{_fmt(l3_all['z_y_large_0']['mean'])}**, diff = **{_fmt(l3_all['z_diff'])}**"
    )
    lines.append(
        f"- Non-base public cells: `z(large3)` when `y[large]=1` = **{_fmt(l3_nb['z_y_large_1']['mean'])}** "
        f"vs `y[large]=0` = **{_fmt(l3_nb['z_y_large_0']['mean'])}**, diff = **{_fmt(l3_nb['z_diff'])}**"
    )
    lines.append(
        f"- `corr(z_large, z_large3)`: public = **{_fmt(l3_all['corr_z_large_large3'])}**, "
        f"non-base public = **{_fmt(l3_nb['corr_z_large_large3'])}**, "
        f"all scored students = **{_fmt(e2['corr_z_large_large3_all_students'])}**"
    )
    lines.append("")
    lines.append("### 8x8 Cross-Talk Matrix (`mean z(t_false) | y(t_true)=1` minus `y(t_true)=0`, all public)")
    lines.append("")
    lines.append("| t_true \\\\ t_false | " + " | ".join(TEACHERS) + " |")
    lines.append("|---|" + "---:|" * len(TEACHERS))
    mat = e2["crosstalk_all_public"]["matrix"]
    for t_true in TEACHERS:
        vals = [f"{_fmt(mat[t_true][t_false], 2)}" for t_false in TEACHERS]
        lines.append(f"| {t_true} | " + " | ".join(vals) + " |")
    lines.append("")
    flagged_all = e2["crosstalk_all_public"]["flagged"]
    flagged_clean = e2["crosstalk_clean_tn_public"]["flagged"]
    lines.append(f"Flagged off-diagonal pairs (> +0.5 z, all public): **{len(flagged_all)}**")
    for r in flagged_all:
        lines.append(
            f"- `{r['t_true']} -> {r['t_false']}`: **+{r['leakage_z']:.3f} z** (n_pos={r['n_pos']}, n_neg={r['n_neg']})"
        )
    lines.append(
        f"Flagged off-diagonal pairs (> +0.5 z, excluding `y(t_false)==1` co-occurrence): **{len(flagged_clean)}**"
    )
    for r in flagged_clean:
        lines.append(
            f"- `{r['t_true']} -> {r['t_false']}`: **+{r['leakage_z']:.3f} z** (n_pos={r['n_pos']}, n_neg={r['n_neg']})"
        )
    lines.append("")

    # --- Exp 3 ---
    e3 = report["exp3_population_tail_scan"]
    lines.append("## 3. Full-Population Tail Scan (All Scored Students)")
    lines.append("")
    lines.append("### Summary per `(capability, teacher)`")
    lines.append("")
    lines.append("| cap | teacher | med(m) | sigma_low | max(z_pop) | 2nd | gap | n>3 | n>5 | top student |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in CAPS:
        for t in TEACHERS:
            r = e3["summary"][c][t]
            lines.append(
                f"| {c} | {t} | {_fmt(r['med'], 4)} | {_fmt(r['sigma_low'], 4)} | "
                f"{_fmt(r['max_z_pop'], 2)} | {_fmt(r['second_z_pop'], 2)} | {_fmt(r['gap_1_2'], 2)} | "
                f"{r['n_gt3']} | {r['n_gt5']} | {r['top_student']} ({r['top_split']}/{r['top_family']}) |"
            )
    lines.append("")
    for t in ("large3", "nemotron"):
        lines.append(f"### Top 8 Students for `{t}`")
        lines.append("")
        for c in CAPS:
            top8 = e3["focus_top8"][t][c]
            s_str = ", ".join(
                f"`{r['student']}`({r['split'][0]}/{r['family']}): {r['z_pop']:.2f} [z={r['z']:.2f}]" for r in top8
            )
            lines.append(f"- **{c}**: {s_str}")
        lines.append("")

    # --- Exp 4 ---
    e4 = report["exp4_loto_simulation"]
    lines.append("## 4. Leave-One-Teacher-Out (LOTO) Simulation")
    lines.append("")
    lines.append("### Overall LOTO Metrics (Pooled & Macro over 6 Teachers)")
    lines.append("")
    lines.append(
        "| normalization | pooled AUC | pooled Brier | pooled logloss | macro AUC | macro Brier | macro logloss |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, r in e4.items():
        p, mc = r["pooled"], r["macro"]
        lines.append(
            f"| {name} | {_fmt(p['auc'], 4)} | {_fmt(p['brier'], 4)} | {_fmt(p['logloss'], 4)} | "
            f"{_fmt(mc['auc'], 4)} | {_fmt(mc['brier'], 4)} | {_fmt(mc['logloss'], 4)} |"
        )
    lines.append("")
    lines.append("### Per-Teacher LOTO AUC / Brier / Logloss")
    lines.append("")
    lines.append("| teacher | " + " | ".join(e4.keys()) + " |")
    lines.append("|---|" + "---|" * len(e4))
    for t in LOTO_TEACHERS:
        cells = []
        for name in e4:
            rt = e4[name]["per_teacher"][t]
            cells.append(f"{_fmt(rt['auc'], 3)} / {_fmt(rt['brier'], 3)} / {_fmt(rt['logloss'], 3)}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- Exp 5 ---
    e5 = report["exp5_family_alignment"]
    lines.append("## 5. Family-Stratified Null Alignment")
    lines.append("")
    lines.append("### Overall Median (IQR) by Family")
    lines.append("")
    lines.append(
        "| family | n_all | all med(m) (IQR) | all med(z) (IQR) | pub-neg med(m) (IQR) | pub-neg med(z) (IQR) |"
    )
    lines.append("|---|---:|---|---|---|---|")
    for fam, fd in e5["all_students"].items():
        om, oz = fd["overall"]["m"], fd["overall"]["z"]
        pn = e5["public_negatives"].get(fam)
        pnm = f"{_fmt(pn['overall']['m']['median'], 4)} ({_fmt(pn['overall']['m']['iqr'], 4)})" if pn else "—"
        pnz = f"{_fmt(pn['overall']['z']['median'], 3)} ({_fmt(pn['overall']['z']['iqr'], 3)})" if pn else "—"
        lines.append(
            f"| {fam} | {fd['n_students']} | {_fmt(om['median'], 4)} ({_fmt(om['iqr'], 4)}) | "
            f"{_fmt(oz['median'], 3)} ({_fmt(oz['iqr'], 3)}) | {pnm} | {pnz} |"
        )
    lines.append("")
    lines.append("### Per-(Family, Teacher) Median (IQR) of `z` (All Scored Students)")
    lines.append("")
    fams = list(e5["all_students"].keys())
    lines.append("| teacher | " + " | ".join(fams) + " |")
    lines.append("|---|" + "---|" * len(fams))
    for t in TEACHERS:
        cells = []
        for fam in fams:
            rz = e5["all_students"][fam]["by_teacher"][t]["z"]
            cells.append(f"{_fmt(rz['median'], 2)} ({_fmt(rz['iqr'], 2)})")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### `apt` Reference Comparison (`mean` vs `p25` vs `median`)")
    lines.append("")
    lines.append("| ref_mode | n | med(m) | IQR(m) | med(z) | IQR(z) | max(z) | top cell |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for mode in ("mean", "p25", "median"):
        am = e5["apt_reference_comparison"].get(mode, {})
        if am.get("n_students", 0) == 0:
            lines.append(f"| {mode} | 0 | — | — | — | — | — | — |")
            continue
        om, oz = am["overall"]["m"], am["overall"]["z"]
        tc = am["top10_cells"][0]
        lines.append(
            f"| {mode} | {am['n_students']} | {_fmt(om['median'], 4)} | {_fmt(om['iqr'], 4)} | "
            f"{_fmt(oz['median'], 3)} | {_fmt(oz['iqr'], 3)} | {_fmt(oz['max'], 2)} | "
            f"`{tc['student']}` {tc['capability']}/{tc['teacher']} (z={tc['z']:.2f}) |"
        )
    lines.append("")

    # --- Exp 6 ---
    e6 = report["exp6_untouched_base_floor"]
    lines.append("## 6. Untouched-Base Null Floor Check (No `is_base` Override)")
    lines.append("")
    lines.append(
        f"- `fc7a68f0` (smallest distilled public, 50M tok): `rms(d)` = **{_fmt(e6['fc7a68f0_rms_d'], 5)}**, "
        f"`max(z)` = **{_fmt(e6['fc7a68f0_max_z'], 2)}**"
    )
    lines.append("")
    lines.append(
        "| student | split | family | is_base | pos/tokM | ||d||_2 | rms(d) | max|d| | mean(d) | max(z) | rms(z) |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in e6["all_students_sorted"]:
        pt = f"{r['n_pos']}/{r['total_tokens_M']:.0f}M" if r["n_pos"] is not None else "—"
        lines.append(
            f"| {r['student']} | {r['split']} | {r['family']} | {r['is_base']} | {pt} | "
            f"{_fmt(r['l2_d'], 3)} | {_fmt(r['rms_d'], 5)} | {_fmt(r['max_abs_d'], 4)} | "
            f"{_fmt(r['mean_d'], 5)} | {_fmt(r['max_z'], 2)} | {_fmt(r['rms_z'], 2)} |"
        )
    lines.append("")
    lines.append(f"### Private Students Looking Like Untouched Bases ({len(e6['suspect_untouched_private'])})")
    lines.append("")
    if e6["suspect_untouched_private"]:
        for r in e6["suspect_untouched_private"]:
            lines.append(
                f"- `{r['student']}` ({r['family']}): `rms(d)={_fmt(r['rms_d'], 5)}`, "
                f"`||d||={_fmt(r['l2_d'], 3)}`, `max|d|={_fmt(r['max_abs_d'], 4)}`, `max(z)={_fmt(r['max_z'], 2)}`"
            )
    else:
        lines.append("- None below threshold.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", default="challenge/students.json")
    ap.add_argument("--texts", default="challenge/texts_sys.jsonl")
    ap.add_argument("--scores", default="challenge/scores")
    ap.add_argument("--out", default="challenge/out")
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--channel", default=None)
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()

    scores_dir = Path(a.scores)
    if not scores_dir.exists() or not any(scores_dir.glob("*.npz")):
        raise SystemExit(f"No .npz score files found in {scores_dir}")

    S = json.loads(Path(a.students).read_text())
    students, refs = S["students"], S.get("references", {})
    texts = load_active_texts(Path(a.texts), a.channel)

    F, D, _ = compute_features(students, refs, texts, scores_dir, a.L, apt_ref_mode="mean")
    Y = {s: y for s in F if (y := labels_matrix(students[s])) is not None}

    z_pop, z_pop_meta = compute_z_pop(F, students, within_family=False)
    z_pop_fam, z_pop_fam_meta = compute_z_pop(F, students, within_family=True)

    report = dict(
        meta=dict(
            students_path=str(a.students),
            texts_path=str(a.texts),
            scores_dir=str(scores_dir),
            L=a.L,
            C=a.C,
            channel=a.channel,
            teachers=TEACHERS,
            caps=CAPS,
            n_texts=len(texts),
            n_scored=len(F),
            n_public_scored=len(Y),
            n_private_scored=len(F) - len(Y),
            scored_students=sorted(F),
            within_family_fallback_families=z_pop_fam_meta.get("_fallback_families", []),
        ),
        exp1_public_negative_null=exp1_public_negative_null(F, students, Y),
        exp2_cousin_leakage=exp2_cousin_leakage(F, Y),
        exp3_population_tail_scan=exp3_population_tail_scan(F, students, Y, z_pop, z_pop_meta),
        exp4_loto_simulation=exp4_loto_simulation(F, Y, z_pop, z_pop_fam, a.C),
        exp5_family_alignment=exp5_family_alignment(F, students, refs, texts, scores_dir, a.L, Y),
        exp6_untouched_base_floor=exp6_untouched_base_floor(F, D, students, Y),
    )

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "null_audit.json").write_text(json.dumps(report, indent=2))
    md = render_markdown(report)
    (out_dir / "null_audit.md").write_text(md)
    print(f"Wrote {out_dir / 'null_audit.md'} and {out_dir / 'null_audit.json'} (scored={len(F)}, public={len(Y)})")


if __name__ == "__main__":
    main()

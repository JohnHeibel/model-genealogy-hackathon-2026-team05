"""Predict one target using only its own next-token probabilities and candidate teacher texts."""

import argparse
import json
import math
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from isolated_identity.identity import PAIRS  # noqa: E402
from isolated_trace_presence.rates import paired_rates  # noqa: E402
from private_forecast.name_extension import add_names, corroborated_names  # noqa: E402
from isolated_loader.controls import choose_transport  # noqa: E402
from isolated_depth.depth import depth_evidence, apply as apply_depth  # noqa: E402

CAPS = ("reasoning", "math", "IF", "agentic")
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
)
PRIOR = 1 / len(TEACHERS)
ANY_TO_CELL = 8 / 15  # A capability belongs to eight of the 15 nonempty subsets.
KNOWN_DISCOVERY_PROMPTS = {
    "reasoning-0102",
    "reasoning-0181",
    "reasoning-0182",
    "reasoning-0193",
}
IDENTITY_PROTOCOL = HERE.parent / "isolated_identity/protocol.json"
SHORT_PANEL_HASH = "0079ea8c08cdd65c571468af8c2ebf80610acc92038fffcec41863e742f7e7af"


def agreed_trace_rates(path, target, snapshot):
    report = load(path)
    if (
        report.get("target") != target
        or report.get("snapshot") != snapshot
        or report.get("panel_sha256") != SHORT_PANEL_HASH
    ):
        raise ValueError("Unexpected weights-only trace panel or checkpoint")
    rows = report["rates"]
    if set(rows) != {
        f"{position}-{fmt}"
        for position in ("unscaled", "scaled")
        for fmt in ("raw", "header")
    }:
        raise ValueError("Missing weights-only trace view")
    if any(
        set(row) != set(TEACHERS) | {"llama405"} or row["llama405"] != 0.5
        for row in rows.values()
    ):
        raise ValueError(
            "The withdrawn candidate must contribute exactly one neutral comparison"
        )
    agreed = {}
    for teacher in TEACHERS:
        # The panel evaluator included the subsequently withdrawn teacher as
        # a tie in all eight comparisons. Remove that known tie algebraically.
        rates = [0.5 + (row[teacher] - 0.5) * 8 / 7 for row in rows.values()]
        if not all(0 < r < 1 for r in rates):
            raise ValueError("Invalid trace win rate")
        agreed[teacher] = (
            min(rates) if min(rates) > 0.5 else max(rates) if max(rates) < 0.5 else 0.5
        )
    return agreed


def load(path):
    return json.loads(path.read_text())


def write_json(path, obj, indent):
    serialized = json.dumps(obj, indent=indent, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as fh:
        temporary = Path(fh.name)
        try:
            fh.write(serialized)
            fh.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def empty():
    return {t: 0.0 for t in TEACHERS}


def text_bank(data):
    bank = {}
    for channel, name in (
        ("answer", "texts_sys.jsonl"),
        ("trace", "texts_reason.jsonl"),
    ):
        with (data / name).open() as fh:
            rows = [json.loads(line) for line in fh]
        if len({r["uid"] for r in rows}) != len(rows):
            raise ValueError("Duplicate probe UID")
        bank[channel] = {r["uid"]: r for r in rows}
    return bank


def pooled_ranks(path, texts):
    """Average paired superiority over teachers on the identical prompt, on a [-1,1] scale."""
    with np.load(path, allow_pickle=False) as z:
        uids = z["uid"].tolist()
        lp, ends, offsets = z["lp"], z["ends"], z["off"]
    if (
        len(uids) != len(set(uids))
        or set(uids) != set(texts)
        or len(offsets) != len(uids) + 1
        or offsets[0] != 0
        or offsets[-1] != len(lp)
        or len(lp) != len(ends)
        or np.any(np.diff(offsets) < 0)
        or not np.isfinite(lp).all()
    ):
        raise ValueError(f"Malformed or incomplete score archive {path}")
    grouped = defaultdict(dict)
    for i, uid in enumerate(uids):
        row = texts[uid]
        # The archived llama405 sample is a 70B proxy. Rendered tool calls have
        # template-specific continuations. Both are excluded from the text channel.
        if (
            row["cand"] == "llama405"
            or row["prompt_id"] in KNOWN_DISCOVERY_PROMPTS
            or row.get("tool_calls")
        ):
            continue
        a, b = offsets[i : i + 2]
        if b <= a or ends[b - 1] < 1:
            continue
        key = (row["domain"], row["prompt_id"], row["prompt"], row.get("system") or "")
        if row["cand"] in grouped[key]:
            raise ValueError(f"Duplicate teacher response for {key[:2]}")
        grouped[key][row["cand"]] = float(lp[a:b].sum(dtype=float) / ends[b - 1])
    vals = defaultdict(list)
    for (cap, *_), group in grouped.items():
        if len(group) >= 2:
            ranks = 2 * (rankdata(list(group.values())) - 1) / (len(group) - 1) - 1
            for t, rank in zip(group, ranks, strict=True):
                vals[cap, t].append(float(rank))
    return {
        c: {t: float(np.mean(vals[c, t])) if vals[c, t] else None for t in TEACHERS}
        for c in CAPS
    }


def identity_evidence(self_id, neutral, groups):
    if self_id is None or neutral is None:
        return empty()
    ids = self_id["token_ids"]
    if ids != neutral["token_ids"]:
        raise ValueError("Identity banks use different token IDs")
    for bank, expected in (
        (self_id, [p[:2] for p in PAIRS]),
        (neutral, [p[2:4] for p in PAIRS]),
    ):
        if [(p["prompt"], p["prefill"]) for p in bank["top_final"]] != expected:
            raise ValueError("Unexpected prompt or prefill")

    def mass(bank, names, i):
        values = [math.exp(bank["names"][name][i][-1]) for name in names]
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Invalid name probability")
        return max(values, default=0.0)

    supports = empty()
    for i, (*_, kind) in enumerate(PAIRS):
        raw = {g: mass(self_id, v[kind], i) for g, v in groups.items()}
        # A small reserved mass keeps rare name tokens from winning on odds ratios alone.
        denom = 1 / len(TEACHERS) + sum(raw.values())
        for g, info in groups.items():
            named = info["teachers"]
            if not named:
                continue
            p, n = raw[g], mass(neutral, info[kind], i)
            # Self-naming share, attenuated when the target also recommends that
            # brand to a generic question. Shared brands split their own vote.
            strength = p / denom * p / (p + n + 0.01)
            for t in named:
                if t in supports:
                    supports[t] += strength / len(named) / len(PAIRS)
    return supports


def forecast(data, ident, bank, profile_path=None, weights_only=False, name_path=None):
    groups = load(IDENTITY_PROTOCOL)["groups"]
    ranks = []
    teacher_rates = dict.fromkeys(TEACHERS, 0.5)
    if weights_only:
        # Weights-only inference never consumes the historical, reference-selected shim.
        if profile_path is None or not profile_path.is_file():
            raise FileNotFoundError(f"Missing independent measurement for {ident}")
        else:
            profile = load(profile_path)
            obs = profile["observations"]
            if set(obs) != {
                "unscaled-raw",
                "unscaled-header",
                "scaled-raw",
                "scaled-header",
            }:
                raise ValueError("Incomplete decoder sensitivity check")
            transport = (
                choose_transport(obs)
                if all("controls" in z for z in obs.values())
                else None
            )
            independent = [
                identity_evidence(z["self"], z["neutral"], groups) for z in obs.values()
            ]
            winners = {max(v, key=v.get) for v in independent}
            votes = (
                {t: min(v[t] for v in independent) for t in TEACHERS}
                if len(winners) == 1
                else empty()
            )
            source = (
                f"Identity, four-view winner agreement={len(winners) == 1}; "
                f"independent short-answer control preference={transport or 'inconclusive'}"
            )
            trace_path = profile_path.with_suffix(".traces.json")
            if bank is not None and trace_path.is_file():
                teacher_rates = agreed_trace_rates(
                    trace_path, ident, profile["report"]["snapshot"]
                )
                source += "; four-view length-matched teacher trace preferences"
    else:
        paths = [data / s / f"{ident}.json" for s in ("selfid_all", "selfid_neutral")]
        pair = [load(p) for p in paths]
        if any(z["key"] != ident for z in pair):
            raise ValueError("Identity archive target mismatch")
        votes = identity_evidence(*pair, groups)
        channels = (
            (("answer", "scores_all"), ("trace", "scores_reason"))
            if bank is not None
            else ()
        )
        for channel, dirname in channels:
            p = data / dirname / f"{ident}.npz"
            ranks.append(pooled_ranks(p, bank[channel]))
            if channel == "trace":
                teacher_rates = paired_rates(
                    p, bank[channel], CAPS, TEACHERS, KNOWN_DISCOVERY_PROMPTS
                )
        source = f"{len(ranks)} text channels; paired identity={all(p.is_file() for p in paths)}"
    p_id = {t: PRIOR + (1 - PRIOR) * ANY_TO_CELL * votes[t] for t in TEACHERS}
    grids = {
        name: {}
        for name in ("domain_text", "identity", "uniform", "text", "trace_presence")
    }
    for c in CAPS:
        for name in grids:
            grids[name][c] = {}
        for t in TEACHERS:
            # Both channels are given equal weight. Missing candidates contribute
            # zero evidence. Remove half of the teacher's cross-domain advantage
            # to temper response-length and general writing-style effects.
            fit = 0.0
            answer_fit = 0.0
            for channel, rr in enumerate(ranks):
                observed = rr[c][t]
                other = [rr[k][t] for k in CAPS if k != c and rr[k][t] is not None]
                if observed is not None:
                    contribution = (
                        observed - (0.5 * np.mean(other) if other else 0.0)
                    ) / 2
                    fit += contribution
                    if channel == 0:
                        answer_fit = contribution
            odds_factor = math.exp(math.log(2) * float(np.clip(fit, -1, 1)))
            for name, start, factor in (
                ("domain_text", p_id[t], odds_factor),
                ("identity", p_id[t], 1.0),
                ("uniform", PRIOR, 1.0),
                ("text", PRIOR, odds_factor),
                (
                    "trace_presence",
                    round(p_id[t], 6),
                    2**answer_fit * teacher_rates[t] / (1 - teacher_rates[t]),
                ),
            ):
                grids[name][c][t] = round(
                    start * factor / (1 - start + start * factor), 6
                )
    depth, status = depth_evidence(data, ident, weights_only=weights_only)
    for old, new in (("trace_presence", "primary"), ("identity", "identity_depth")):
        grids[new] = {
            c: {t: round(p, 6) for t, p in row.items()}
            for c, row in apply_depth(grids[old], depth).items()
        }
    if name_path is not None and not weights_only:
        evidence = corroborated_names(name_path, ident, TEACHERS)
        for old, new in (
            ("primary", "full_names"),
            ("identity_depth", "identity_full_names"),
        ):
            grids[new] = add_names(grids[old], evidence, ANY_TO_CELL)
    else:
        evidence = None
        grids["full_names"] = grids["primary"]
        grids["identity_full_names"] = grids["identity_depth"]
    return grids, {
        "source": source,
        "name_support": votes,
        "intermediate_layers": status,
        "teacher_trace_win_rate": teacher_rates,
        "full_name_support": evidence,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE.parent / "isolated_inputs")
    ap.add_argument("--profiles", type=Path, default=HERE / "independent_70b")
    ap.add_argument(
        "--names",
        type=Path,
        help="Add this target's frozen full-name observation, if supplied",
    )
    ap.add_argument(
        "--identity-only",
        action="store_true",
        help="Run entirely from the student's self and neutral identity banks",
    )
    ap.add_argument("--target", help="Score a single checkpoint ID. No roster is read.")
    ap.add_argument(
        "--weights-only",
        action="store_true",
        help="Use decoder sensitivity data for this target",
    )
    ap.add_argument("--split", choices=("public", "all"), default="all")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bank = None if a.identity_only else text_bank(a.data)
    choice = (
        "identity_full_names"
        if a.identity_only
        else "full_names"
        if a.names
        else "primary"
    )
    if a.target:
        if not re.fullmatch("[a-f0-9]{8}", a.target):
            ap.error("Use the eight-character checkpoint prefix")
        grids, _ = forecast(
            a.data,
            a.target,
            bank,
            a.profiles / f"{a.target}.json",
            a.weights_only,
            a.names / f"{a.target}.json" if a.names else None,
        )
        write_json(a.out, grids[choice], 2)
        return
    roster = load(a.data / "students.json")["students"]
    outputs = defaultdict(dict)
    public = defaultdict(dict)
    audit = {}
    for key, entry in roster.items():
        if a.split == "public" and entry["split"] != "public":
            continue
        repo = entry["repo"]
        grids, audit[key] = forecast(
            a.data,
            key,
            bank,
            a.profiles / f"{key}.json",
            entry["weights_only"],
            a.names / f"{key}.json" if a.names else None,
        )
        for name, grid in grids.items():
            outputs[name][repo] = grid
            measured = a.names is not None or name not in (
                "full_names",
                "identity_full_names",
            )
            if entry["split"] == "public" and measured:
                public[name][repo] = grid
    a.out.mkdir(parents=True, exist_ok=True)
    if choice != "primary":
        public["before_full_names" if a.names else "combined"] = public["primary"]
        public["primary"] = public[
            "identity_depth" if a.identity_only and not a.names else choice
        ]
    for name, data in {
        "predictions": outputs[choice],
        "predictions_identity_only": outputs["identity_full_names"],
        "public_ablation": public,
        "provenance": audit,
    }.items():
        write_json(a.out / f"{name}.json", data, 1)


if __name__ == "__main__":
    main()

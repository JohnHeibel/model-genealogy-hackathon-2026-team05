"""Verify each target's raw trace archives and assemble its small inference input."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from trace_panel import DOMAINS, EXCLUDED, TEACHERS


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from isolated_trace_presence.rates import paired_rates  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--observations", type=Path, default=HERE / "trace_observations")
    p.add_argument("--panel", type=Path, default=HERE / "short_traces.jsonl")
    p.add_argument(
        "--profiles",
        type=Path,
        default=HERE.parent / "private_forecast/independent_70b",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch("[a-f0-9]{8}", a.target):
        p.error("Use the eight-character target prefix")
    src = a.observations / a.target
    report = json.loads((src / "summary.json").read_text())
    compat = json.loads((src / "compatibility.json").read_text())
    identity = json.loads((a.profiles / f"{a.target}.json").read_text())["report"]
    if identity != compat:
        raise ValueError("Incompatible checkpoint or decoder")
    if report["panel_sha256"] != hashlib.sha256(a.panel.read_bytes()).hexdigest():
        raise ValueError("The measured text panel differs from the supplied bank")
    rows = [json.loads(s) for s in a.panel.read_text().splitlines()]
    bank = {r["uid"]: r for r in rows}
    if len(bank) != 192 or len(rows) != 192:
        raise ValueError("Incomplete fixed panel")
    rates = {}
    for position in ("unscaled", "scaled"):
        for transport in ("raw", "header"):
            view = f"{position}-{transport}"
            rates[view] = paired_rates(
                src / f"{view}.npz", bank, DOMAINS, TEACHERS, EXCLUDED
            )
    if rates != report["rates"]:
        raise ValueError("Computed rates differ from the logged GPU results")
    result = {"target": a.target, "snapshot": identity["snapshot"], **report}
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / f"{a.target}.traces.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

"""Send only genuine public forecasts to the official dry-run route."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from probe_scoring import dry_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=HERE / "results")
    a = ap.parse_args()
    roster = json.loads((HERE.parent / "isolated_inputs/students.json").read_text())[
        "students"
    ]
    public = {r["repo"] for r in roster.values() if r["split"] == "public"}
    panels = json.loads((a.dir / "public_ablation.json").read_text())
    manifest = json.loads((HERE / "live_manifest.json").read_text())
    results = {}
    scored = {}
    for name, panel in panels.items():
        if set(panel) != public:
            raise ValueError("Dry-run input must exactly match the public roster")
        for repo, grid in panel.items():
            if set(grid) != set(manifest["capabilities"]) or any(
                set(row) != set(manifest["students"][repo]["teachers"])
                for row in grid.values()
            ):
                raise ValueError(
                    "Predictions do not match the official capability and teacher roster"
                )
        payload = json.dumps(panel, sort_keys=True, allow_nan=False)
        if payload not in scored:
            scored[payload] = dry_run(panel)
        r = scored[payload]
        if set(r.get("public_student_scores") or {}) != public:
            raise RuntimeError(f"Public scoring failed for {name}: {r}")
        results[name] = r
        print(name, round(r["public_score"], 3), flush=True)
    (a.dir / "official_public.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

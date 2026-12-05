"""Validate the official grid and replay each prediction with only one target present."""

import argparse
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
CHALLENGE = HERE.parent
CAPS = {"reasoning", "math", "IF", "agentic"}
TEACHERS = {
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "nemotron",
}
STATIC_FILES = (
    "private_forecast/predict.py",
    "private_forecast/name_extension.py",
    "isolated_identity/identity.py",
    "isolated_identity/protocol.json",
    "isolated_loader/controls.py",
    "isolated_loader/identity_queries.json",
    "isolated_depth/depth.py",
    "isolated_trace_presence/rates.py",
)
CHANNELS = {
    "selfid_all": ".json",
    "selfid_neutral": ".json",
    "scores_all": ".npz",
    "scores_reason": ".npz",
}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def check_grid(grid, repo):
    if not isinstance(grid, dict) or set(grid) != CAPS:
        raise ValueError(f"Unexpected capability set for {repo}")
    for cap, row in grid.items():
        if not isinstance(row, dict) or set(row) != TEACHERS:
            raise ValueError(f"Unexpected teacher set for {repo}/{cap}")
        for teacher, value in row.items():
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Invalid probability for {repo}/{cap}/{teacher}")


def check_structure(roster, published, predictions, public_panel):
    if set(published["capabilities"]) != CAPS or any(
        set(entry["teachers"]) != TEACHERS for entry in published["students"].values()
    ):
        raise ValueError("Forecast schema differs from official manifest")
    official = {repo: entry["split"] for repo, entry in published["students"].items()}
    if Counter(official.values()) != {
        "public": 9,
        "private": 34,
    }:
        raise ValueError(
            "Published roster must contain 9 unique public and 34 unique private repositories"
        )
    local = {}
    for target, entry in roster.items():
        repo = entry["repo"]
        if not re.fullmatch(r"[a-f0-9]{8}", target) or not repo.rsplit("/", 1)[
            -1
        ].startswith(target):
            raise ValueError(f"Roster key does not identify the repository: {target}")
        if repo in local or type(entry["weights_only"]) is not bool:
            raise ValueError(
                f"Duplicate repository or invalid weights_only field: {repo}"
            )
        local[repo] = entry["split"]
    if local != official or set(predictions) != set(official):
        raise ValueError(
            "Roster or submission repository IDs differ from the published roster"
        )
    public_repos = {repo for repo, split in official.items() if split == "public"}
    if set(public_panel) != public_repos:
        raise ValueError(
            "Primary ablation repository IDs differ from the published public split"
        )
    private_cells = 0
    for repo, grid in predictions.items():
        check_grid(grid, repo)
        if repo in public_repos:
            check_grid(public_panel[repo], repo)
            if grid != public_panel[repo]:
                raise ValueError(
                    f"Primary public ablation differs from the submission: {repo}"
                )
        else:
            private_cells += sum(len(row) for row in grid.values())
    if private_cells != 34 * len(CAPS) * len(TEACHERS):
        raise ValueError(f"Incomplete private forecast with {private_cells} cells")
    return private_cells


def copy_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest, follow_symlinks=True)


def replay_one(args, target, entry, expected, identity_only=False):
    with tempfile.TemporaryDirectory(prefix="forecast-replay-") as temp:
        root = Path(temp).resolve()
        staged = root / "challenge"
        for path in STATIC_FILES:
            copy_file(CHALLENGE / path, staged / path)
        data, profiles = staged / "inputs", staged / "profiles"
        data.mkdir()
        if not identity_only:
            for name in ("texts_sys.jsonl", "texts_reason.jsonl"):
                copy_file(args.data / name, data / name)
        output = root / "one-grid.json"
        cmd = [
            sys.executable,
            "-IB",
            str(Path(__file__).resolve()),
            "--replay-cli",
            str(staged / "private_forecast/predict.py"),
            "--target",
            target,
            "--data",
            str(data),
            "--profiles",
            str(profiles),
            "--out",
            str(output),
        ]
        if identity_only:
            cmd.append("--identity-only")
        if entry["weights_only"]:
            cmd.append("--weights-only")
        else:
            for channel, suffix in CHANNELS.items():
                if identity_only and suffix == ".npz":
                    continue
                path = Path(channel) / (target + suffix)
                if (args.data / path).is_file():
                    copy_file(args.data / path, data / path)
        profile = target + ".json"
        if (args.profiles / profile).is_file():
            copy_file(args.profiles / profile, profiles / profile)
        elif entry["weights_only"]:
            raise ValueError(
                f"Independent decoder profile missing for weights-only target {target}"
            )
        if entry["weights_only"] and not identity_only:
            trace_file = f"{target}.traces.json"
            if (args.profiles / trace_file).is_file():
                copy_file(args.profiles / trace_file, profiles / trace_file)
        if args.names is not None:
            names = staged / "names"
            if (args.names / profile).is_file():
                copy_file(args.names / profile, names / profile)
            cmd.extend(["--names", str(names)])
        environment = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        proc = subprocess.run(
            cmd, cwd=root, env=environment, capture_output=True, text=True, check=False
        )
        if proc.returncode:
            raise RuntimeError(f"Single-target CLI failed for {target}\n{proc.stderr}")
        replayed = read(output)
        check_grid(replayed, target)
        if replayed != expected:
            diff = next(
                (cap, teacher)
                for cap in sorted(CAPS)
                for teacher in sorted(TEACHERS)
                if replayed[cap][teacher] != expected[cap][teacher]
            )
            cap, teacher = diff
            raise ValueError(
                f"Replay differed for {target}/{cap}/{teacher}: {replayed[cap][teacher]} vs {expected[cap][teacher]}"
            )


def run_staged_cli():
    # The interpreter and its installed packages can reside in the source tree.
    # Disallow Python file reads and directory listings from the rest of that tree.
    project = CHALLENGE.parent.resolve()
    runtime = Path(sys.prefix).resolve()

    def guard(event, args):
        if (
            event in {"open", "os.listdir", "os.scandir"}
            and args
            and isinstance(args[0], (str, bytes))
        ):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(project) and not path.is_relative_to(runtime):
                raise PermissionError(
                    f"Single-target predictor tried to access the source workspace: {path}"
                )

    sys.addaudithook(guard)
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_path(sys.argv[0], run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CHALLENGE / "isolated_inputs")
    parser.add_argument("--profiles", type=Path, default=HERE / "independent_70b")
    parser.add_argument(
        "--names",
        type=Path,
        help="Optional single-target full-name observations directory",
    )
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--published",
        type=Path,
        default=HERE / "live_manifest.json",
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    roster = read(args.data / "students.json")["students"]
    predictions = read(args.results / "predictions.json")
    identity_predictions = read(args.results / "predictions_identity_only.json")
    ablation = read(args.results / "public_ablation.json")
    published = read(args.published)
    cells = check_structure(roster, published, predictions, ablation["primary"])
    check_structure(
        roster,
        published,
        identity_predictions,
        ablation["identity_full_names" if args.names else "identity_depth"],
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                replay_one, args, target, entry, panel[entry["repo"]], identity_only
            )
            for target, entry in roster.items()
            for identity_only, panel in (
                (False, predictions),
                (True, identity_predictions),
            )
        ]
        for future in futures:
            future.result()
    print(
        json.dumps(
            {
                "identical_single_target_replays": len(roster),
                "identical_identity_only_replays_without_text_or_npz": len(roster),
                "public_students": 9,
                "private_students": 34,
                "private_cells": cells,
                "total_cells": len(CAPS) * len(TEACHERS) * len(roster),
                "public_matches_primary_ablation": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--replay-cli"]:
        run_staged_cli()
    else:
        main()

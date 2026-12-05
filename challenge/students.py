"""The challenge's student table (challenge/students.json) from the manifest, HF metadata and public answer keys.

  python challenge/students.py --meta data/challenge/students_meta.json --keys data/challenge/answer_keys \
      --out challenge/students.json

Each entry: key (first 8 hex of the repo name), repo, revision, split, family, base (the key of the reference
checkpoint for its family, or null), weights_only,
load_from (a local folder to load instead), labels {capability: {teacher: 0/1}} and tokens (public only).
References that are not students (e.g. openai/gpt-oss-20b) are listed under "references".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FAMILY = {
    "gemma4_unified": "g12",
    "gemma4_unified_text": "g12",
    "gemma4": "g31",
    "gemma4_text": "g31",
    "gpt_oss": "oss",
    "apertus1p5_text": "apt",
    None: "w70",
}
# reference checkpoint per family: the public untouched bases for Gemma; the official release for gpt-oss.
# Apertus has no known base (null: centre across the family instead). The weights-only students are Llama 3.1
# 70B Instruct fine-tunes; john-1 built loadable folders for them and downloaded that base (AGENTS.md server).
BASE = {
    "g12": "1332faaf",
    "g31": "f1321ca9",
    "oss": "oss_base",
    "apt": None,
    "w70": "w70_base",
}
W70_DIR = "/home/team05/agents/john-1/w70"
REFERENCES = {
    "oss_base": dict(repo="openai/gpt-oss-20b", revision=None, family="oss", mxfp4_dequantize=True),
    "w70_base": dict(repo=f"{W70_DIR}/base", revision=None, family="w70"),
}
CAPS = ["reasoning", "math", "IF", "agentic"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = json.loads(Path(a.meta).read_text())
    students = {}
    for r in rows:
        name = r["id"].split("/")[1]
        key = name[:8]
        fam = FAMILY[r.get("model_type")]
        e = dict(
            repo=r["id"],
            revision=r["rev"],
            split=r["split"],
            family=fam,
            base=BASE[fam],
            weights_only=r.get("model_type") is None,
            model_type=r.get("model_type"),
        )
        if fam == "w70":  # load from the shim folder; repo stays the submission key
            e["load_from"] = f"{W70_DIR}/{name[:6]}"
        ak = Path(a.keys) / f"{name}.json"
        if ak.exists():
            d = json.loads(ak.read_text())
            e["labels"] = d["ground_truth"]
            e["tokens"] = d["token_ground_truth"]
        students[key] = e
    assert len(students) == len(rows), "8-hex keys collide"
    Path(a.out).write_text(json.dumps(dict(capabilities=CAPS, students=students, references=REFERENCES), indent=1))
    from collections import Counter

    print(
        len(students),
        "students",
        Counter((e["family"], e["split"]) for e in students.values()),
    )


if __name__ == "__main__":
    main()

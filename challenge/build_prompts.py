"""Build the per-capability probe prompts for the challenge (reasoning, math, IF, agentic) from public benchmarks.

Rows come from the Hugging Face dataset viewer API (small JSON pages, no dataset download). Selection is seeded and
written once; rerunning with the same seed rebuilds the same file. Output lines follow experiments/dayof_tools.py
sample's format: {prompt_id, domain, prompt, system?, source}.

  python challenge/build_prompts.py --out challenge/prompts.jsonl [--per-capability 100] [--seed 20261205]

Sources (an assumption: the organizers' distillation prompts are unknown):
  math       GSM8K test, MATH-500
  reasoning  ARC-Challenge test, MMLU-Pro test (non-math categories), BBH (six tasks), MBPP test (code)
  IF         IFEval
  agentic    glaive-function-calling-v2 (tools in the system prompt), hermes-function-calling-v1 single-turn
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

API = "https://datasets-server.huggingface.co"


def _get(path: str, **q) -> dict:
    import time
    import urllib.error
    import urllib.parse
    import urllib.request

    url = f"{API}/{path}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(url, headers={"User-Agent": "genealogy-prompts/0.1"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 5 * 2**attempt))
    raise RuntimeError("unreachable")


def n_rows(ds: str, config: str, split: str) -> int:
    d = _get("size", dataset=ds)
    for s in d["size"]["splits"]:
        if s["config"] == config and s["split"] == split:
            return s["num_rows"]
    raise KeyError((ds, config, split))


def rows(
    ds: str,
    config: str,
    split: str,
    k: int,
    rng: random.Random,
    pool: int | None = None,
) -> list[dict]:
    """About 2k rows (filters may drop some) from a few randomly placed pages of 100, shuffled: few requests."""
    total = n_rows(ds, config, split)
    pool = min(total, pool or total)
    n_pages = max(1, -(-pool // 100))
    pages = sorted(rng.sample(range(n_pages), min(n_pages, -(-(k * 2) // 100) + 1)))
    out = []
    for page in pages:
        got = _get(
            "rows",
            dataset=ds,
            config=config,
            split=split,
            offset=page * 100,
            length=100,
        )["rows"]
        out += [r["row"] | {"_row": r["row_idx"]} for r in got]
    rng.shuffle(out)
    return out[: k * 2]


def letters(options: list[str]) -> str:
    return "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options))


def take(cands: list[dict], k: int, max_chars: int = 3000) -> list[dict]:
    return [c for c in cands if len(c["prompt"]) + len(c.get("system") or "") <= max_chars][:k]


def build(per_cap: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    half, quarter = per_cap // 2, per_cap // 4
    out: list[dict] = []

    # math
    g = [
        dict(source="gsm8k", src_id=r["_row"], prompt=r["question"])
        for r in rows("openai/gsm8k", "main", "test", half, rng)
    ]
    m = [
        dict(source="math500", src_id=r["unique_id"], prompt=r["problem"])
        for r in rows("HuggingFaceH4/MATH-500", "default", "test", per_cap - half, rng)
    ]
    out += [x | {"domain": "math"} for x in take(g, half) + take(m, per_cap - half)]

    # reasoning
    arc = [
        dict(
            source="arc_challenge",
            src_id=r["id"],
            prompt=f"{r['question']}\n\n{letters(r['choices']['text'])}",
        )
        for r in rows("allenai/ai2_arc", "ARC-Challenge", "test", quarter, rng)
    ]
    mp = [r for r in rows("TIGER-Lab/MMLU-Pro", "default", "test", quarter * 3, rng) if r["category"] != "math"]
    mp = [
        dict(
            source="mmlu_pro",
            src_id=r["question_id"],
            prompt=f"{r['question']}\n\n{letters(r['options'])}",
        )
        for r in mp
    ]
    bbh = []
    tasks = [
        "logical_deduction_five_objects",
        "date_understanding",
        "causal_judgement",
        "formal_fallacies",
        "navigate",
        "web_of_lies",
    ]
    per_task = -(-quarter // len(tasks))
    for t in tasks:
        bbh += [
            dict(source=f"bbh_{t}", src_id=r["_row"], prompt=r["input"])
            for r in rows("lukaemon/bbh", t, "test", per_task, rng)
        ][:per_task]
    rng.shuffle(bbh)
    mb = [
        dict(
            source="mbpp",
            src_id=r["task_id"],
            prompt=f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}",
        )
        for r in rows("google-research-datasets/mbpp", "full", "test", quarter, rng)
    ]
    k_last = per_cap - 3 * quarter
    out += [
        x | {"domain": "reasoning"}
        for x in take(arc, quarter) + take(mp, quarter) + take(bbh, quarter) + take(mb, k_last)
    ]

    # IF
    ife = [
        dict(source="ifeval", src_id=r["key"], prompt=r["prompt"])
        for r in rows("google/IFEval", "default", "train", per_cap, rng)
    ]
    out += [x | {"domain": "IF"} for x in take(ife, per_cap)]

    # agentic: tools described in the system prompt; first user turn
    gl = []
    for r in rows(
        "glaiveai/glaive-function-calling-v2",
        "default",
        "train",
        half * 3,
        rng,
        pool=20000,
    ):
        sys_ = re.sub(r"^SYSTEM:\s*", "", r["system"]).strip()
        mu = re.search(r"USER:\s*(.*?)\s*(?:ASSISTANT:|$)", r["chat"], re.S)
        if "functions" in sys_ and "{" in sys_ and mu and mu.group(1).strip():
            gl.append(
                dict(
                    source="glaive_fc_v2",
                    src_id=r["_row"],
                    system=sys_,
                    prompt=mu.group(1).strip(),
                )
            )
    he = []
    # pages of this set are grouped by task, and some pages hold only very long tool lists: draw from more pages
    for r in rows(
        "NousResearch/hermes-function-calling-v1",
        "func_calling_singleturn",
        "train",
        (per_cap - half) * 8,
        rng,
    ):
        conv = {c["from"]: c["value"] for c in r["conversations"]}
        if conv.get("system") and conv.get("human"):
            he.append(
                dict(
                    source="hermes_fc_singleturn",
                    src_id=r["id"],
                    system=conv["system"],
                    prompt=conv["human"],
                )
            )
    out += [x | {"domain": "agentic"} for x in take(gl, half, 4000) + take(he, per_cap - half, 6000)]

    for i, x in enumerate(out):
        x["prompt_id"] = f"{x['domain']}-{i:04d}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-capability", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    prompts = build(a.per_capability, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for p in prompts:
            f.write(
                json.dumps(
                    {
                        k: p[k]
                        for k in (
                            "prompt_id",
                            "domain",
                            "prompt",
                            "system",
                            "source",
                            "src_id",
                        )
                        if k in p
                    }
                )
                + "\n"
            )
    from collections import Counter

    print(Counter(p["domain"] for p in prompts))
    print(
        Counter(
            (
                p["domain"],
                p["source"].split("_")[0] if p["source"].startswith("bbh") else p["source"],
            )
            for p in prompts
        )
    )
    lens = {
        d: sum(len(p["prompt"]) + len(p.get("system") or "") for p in prompts if p["domain"] == d)
        / max(1, sum(p["domain"] == d for p in prompts))
        for d in {p["domain"] for p in prompts}
    }
    print("mean chars (system+prompt):", {k: round(v) for k, v in lens.items()})


if __name__ == "__main__":
    main()

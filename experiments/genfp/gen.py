"""Generation fingerprinting, step 1: let each student answer a fixed probe set.

The probes are a subset of the prompts the teachers answered (challenge/prompts via
reid-1's texts_sys.jsonl), with the same system prompts. Each student answers in its
own chat template; the answers are later classified by which teacher they read like.

    CUDA_VISIBLE_DEVICES=0 uv run --locked python experiments/genfp/gen.py \
        --texts texts_sys.jsonl --out gens/ --per-domain 25 \
        --students-json challenge/students.json --select public,refs [--shard 0/4]
    # or --student KEY=REPO[@REV] (repeatable)

Writes <out>/<key>.jsonl: one line per probe with prompt_id, domain and the decoded
answer (special tokens removed). A student whose file exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "challenge"))
from score import load_model, messages  # noqa: E402  # ty: ignore[import-not-found]

DOMAINS = ["reasoning", "math", "IF", "agentic"]


def probe_set(texts_path: str, per_domain: int) -> list[dict]:
    """The first `per_domain` prompt ids per domain that every teacher answered."""
    by_pid: dict[str, dict] = {}
    teachers: dict[str, set] = {}
    for line in Path(texts_path).read_text().splitlines():
        t = json.loads(line)
        by_pid.setdefault(t["prompt_id"], t)
        teachers.setdefault(t["prompt_id"], set()).add(t["cand"])
    n_teachers = max(len(v) for v in teachers.values())
    out = []
    for d in DOMAINS:
        pids = sorted(p for p, t in by_pid.items() if t["domain"] == d and len(teachers[p]) == n_teachers)
        for p in pids[:per_domain]:
            t = by_pid[p]
            out.append({k: t.get(k) for k in ("prompt_id", "domain", "prompt", "system")})
    return out


def queue_from(args) -> list[tuple[str, str, bool]]:
    q = []
    for s in args.student or []:
        key, _, repo = s.partition("=")
        q.append((key, repo, args.mxfp4_dequantize))
    if args.students_json:
        S = json.loads(Path(args.students_json).read_text())
        fams = None
        groups = []
        for g in args.select.split(","):
            if g.startswith("fam:"):
                fams = set(g[4:].split("+"))
            else:
                groups.append(g)
        for g in groups:
            if g == "refs":
                for k, e in S.get("references", {}).items():
                    if fams is None or e["family"] in fams:
                        rev = f"@{e['revision']}" if e.get("revision") else ""
                        q.append((k, e["repo"] + rev, bool(e.get("mxfp4_dequantize"))))
            else:
                for k, e in S["students"].items():
                    if e["split"] == g and not e.get("weights_only") and (fams is None or e["family"] in fams):
                        rev = f"@{e['revision']}" if e.get("revision") else ""
                        q.append((k, e["repo"] + rev, False))
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        q = q[i::n]
    return q


def generate_all(key: str, spec: str, mx: bool, probes: list[dict], out: Path, a) -> dict:
    repo, _, rev = spec.partition("@")
    t0 = time.time()
    tok: Any = AutoTokenizer.from_pretrained(repo, revision=rev or None)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model: Any = load_model(repo, rev or None, "bfloat16", mx)
    t1 = time.time()
    kw = {"enable_thinking": True} if a.think else {}  # templates without the switch ignore it
    prompts = [tok.apply_chat_template(messages(p), tokenize=False, add_generation_prompt=True, **kw) for p in probes]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    answers: dict[int, str] = {}
    torch.manual_seed(a.seed)
    bs = a.batch
    i = 0
    while i < len(order):
        idx = order[i : i + bs]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        try:
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=a.max_new,
                    do_sample=True,
                    temperature=a.temperature,
                    top_p=0.95,
                    top_k=0,
                    pad_token_id=tok.pad_token_id,
                )
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  {key}: out of memory, batch {bs}", flush=True)
            continue
        new = gen[:, enc["input_ids"].shape[1] :]
        for j, row in zip(idx, new):
            answers[j] = tok.decode(row, skip_special_tokens=True)
        i += len(idx)
    t2 = time.time()
    with open(out / f"{key}.jsonl.tmp", "w") as fh:
        for j, p in enumerate(probes):
            fh.write(
                json.dumps({"key": key, "prompt_id": p["prompt_id"], "domain": p["domain"], "text": answers[j]}) + "\n"
            )
    os.replace(out / f"{key}.jsonl.tmp", out / f"{key}.jsonl")
    del model
    torch.cuda.empty_cache()
    return dict(key=key, load_s=round(t1 - t0), gen_s=round(t2 - t1), n=len(probes), batch=bs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-domain", type=int, default=25)
    ap.add_argument("--student", action="append")
    ap.add_argument("--students-json")
    ap.add_argument("--select", default="public,refs")
    ap.add_argument("--shard")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mxfp4-dequantize", action="store_true")
    ap.add_argument("--think", action="store_true", help="enable_thinking=True in the chat template (Gemma 4)")
    ap.add_argument("--limit", type=int, help="only the first N probes (smoke test)")
    a = ap.parse_args()
    if torch.cuda.is_available() and "CUDA_VISIBLE_DEVICES" not in os.environ:
        sys.exit("set CUDA_VISIBLE_DEVICES (AGENTS.md)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probes = probe_set(a.texts, a.per_domain)
    if a.limit:
        probes = probes[:: max(1, len(probes) // a.limit)][: a.limit]
    (out / "probes.json").write_text(json.dumps(probes, indent=1))
    q = queue_from(a)
    print(f"{len(probes)} probes; {len(q)} models queued: {[k for k, _, _ in q]}", flush=True)
    for key, spec, mx in q:
        if (out / f"{key}.jsonl").exists():
            print(f"skip {key}", flush=True)
            continue
        try:
            print(json.dumps(generate_all(key, spec, mx, probes, out, a)), flush=True)
        except Exception as e:  # noqa: BLE001 - keep going with the next model
            print(f"FAILED {key}: {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()

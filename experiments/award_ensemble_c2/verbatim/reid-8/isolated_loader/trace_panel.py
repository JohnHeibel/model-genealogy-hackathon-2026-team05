"""Select the fixed teacher-only panel or measure it under one target's four decoder views."""

import argparse
import gc
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


DOMAINS = ("reasoning", "math", "IF", "agentic")
TEACHERS = (
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
)
TRACED = {"large", "beam", "inkling", "muse", "ergo", "nemotron"}
EXCLUDED = {"reasoning-0102", "reasoning-0181", "reasoning-0182", "reasoning-0193"}


def panel(source):
    blocks = defaultdict(dict)
    for line in source.read_text().splitlines():
        row = json.loads(line)
        pid, cap, t = row["prompt_id"], row["domain"], row["cand"]
        prompt, system = row["prompt"], row.get("system") or ""
        if (
            pid in EXCLUDED
            or t not in TRACED
            or row.get("tool_calls")
            or len(prompt) + len(system) > 1600
        ):
            continue
        key = cap, pid, prompt, system
        if t in blocks[key]:
            raise ValueError("Candidate has two responses to a matched question")
        blocks[key][t] = row
    rows = []
    for cap in DOMAINS:
        keys = [k for k, v in blocks.items() if k[0] == cap and set(v) == TRACED]
        if len(keys) < 8:
            raise ValueError(f"Too few complete prompts in {cap}")
        keys.sort(
            key=lambda k: hashlib.sha256(
                json.dumps(k, ensure_ascii=False).encode()
            ).digest()
        )
        for key in keys[:8]:
            for t in sorted(TRACED):
                row = blocks[key][t].copy()
                row["resp"] = row["resp"][:192]
                rows.append(row)
    return rows


def measure(rows, views, out):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from score import encode, token_logprobs
    from rates import paired_rates

    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 2:
        raise ValueError("The weights-only checkpoint requires two reserved GPUs")
    bank = {r["uid"]: r for r in rows}
    if len(rows) != len(bank) or len(rows) != 32 * 6:
        raise ValueError("Invalid panel coverage")
    rates = {}
    out.mkdir(parents=True, exist_ok=True)
    for position in ("unscaled", "scaled"):
        model = AutoModelForCausalLM.from_pretrained(
            views / f"{position}-raw",
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        ).eval()
        for fmt in ("header", "raw"):
            key = f"{position}-{fmt}"
            tok = AutoTokenizer.from_pretrained(views / key, local_files_only=True)
            seqs, starts, ends = zip(
                *(encode(tok, row, 192) for row in rows), strict=True
            )
            lps = token_logprobs(
                model, seqs, starts, tok.eos_token_id, 2048, max_logit_positions=320
            )
            if any(len(x) != len(e) for x, e in zip(lps, ends, strict=True)):
                raise ValueError("Inconsistent trace token boundaries")
            path = out / f"{key}.npz"
            np.savez_compressed(
                path,
                uid=list(bank),
                lp=np.concatenate(lps),
                ends=np.concatenate(ends),
                off=np.cumsum([0] + [len(x) for x in lps]),
            )
            rates[key] = paired_rates(path, bank, DOMAINS, TEACHERS, EXCLUDED)
            print(f"{key} finished", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select-from", type=Path)
    mode.add_argument("--views", type=Path)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.select_from:
        bank = panel(a.select_from)
        a.panel.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in bank) + "\n"
        )
        return
    if not a.out:
        ap.error("--views requires --out")
    rows = [json.loads(s) for s in a.panel.read_text().splitlines()]
    rates = measure(rows, a.views, a.out)
    result = {
        "panel_sha256": hashlib.sha256(a.panel.read_bytes()).hexdigest(),
        "rates": rates,
    }
    (a.out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

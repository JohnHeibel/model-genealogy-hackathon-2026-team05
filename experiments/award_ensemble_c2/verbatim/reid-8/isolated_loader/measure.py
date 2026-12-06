"""Read one raw target, then measure name probabilities under four decoder conventions."""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inspect_target import (
    build_views,
    config,
    geometry,
    inspect_shards,
    tokenizer_check,
)
from controls import CONTROL_ITEMS


def score_controls(model, tokenizer):
    device = model.get_input_embeddings().weight.device
    result = {}
    for question, answer in CONTROL_ITEMS:
        names = [
            tokenizer.encode(s, add_special_tokens=False)
            for s in (answer, " " + answer)
        ]
        indices = sorted({ids[0] for ids in names if len(ids) == 1})
        if not indices:
            raise ValueError(
                f"Control answer cannot be represented by one token: {answer}"
            )
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        seq = tokenizer(prefix, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            logits = model(input_ids=seq.input_ids.to(device), use_cache=False).logits[
                0, -1
            ]
            result[question] = float(
                logits.float().log_softmax(-1)[indices].logsumexp(0)
            )
    return result


def score(model, tokenizer, rows, names):
    device = model.get_input_embeddings().weight.device
    ids = {
        name: sorted(
            {
                tokenizer.encode(s, add_special_tokens=False)[0]
                for s in (name, " " + name)
            }
        )
        for name in names
    }
    out = {"names": {n: [] for n in names}, "top_final": [], "token_ids": ids}
    for question, prefill in rows:
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        seq = tokenizer(prefix + prefill, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            logits = model(input_ids=seq.input_ids.to(device), use_cache=False).logits[
                0, -1
            ]
            lp = logits.float().log_softmax(-1)
        if not torch.isfinite(lp).all():
            raise ValueError("Nonfinite next-token log probabilities")
        for name, indexes in ids.items():
            out["names"][name].append([float(lp[indexes].logsumexp(0))])
        out["top_final"].append({"prompt": question, "prefill": prefill})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("weights", "tokenizer", "prompts", "views", "out"):
        ap.add_argument("--" + flag, type=Path, required=True)
    ap.add_argument(
        "--existing",
        type=Path,
        help="Add control observations to this target's previous run",
    )
    a = ap.parse_args()
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 2:
        ap.error("Select two reserved GPUs")
    bank = json.loads(a.prompts.read_text())
    schema, files, total = inspect_shards(a.weights)
    geo = geometry(schema)
    tok_hash = tokenizer_check(a.tokenizer, geo["vocab"])
    profiles = {"unscaled": config(geo, False), "scaled": config(geo, True)}
    report = dict(geometry=geo, tokenizer_sha256=tok_hash, snapshot=a.weights.name)
    if a.existing:
        old = json.loads(a.existing.read_text())
        if old["report"] != report:
            raise ValueError(
                "Existing observations came from another checkpoint or decoder"
            )
        observations = old["observations"]
    else:
        build_views(a.views, a.tokenizer, profiles, files, total, report)
        observations = {}
    for profile in profiles:
        model = AutoModelForCausalLM.from_pretrained(
            a.views / f"{profile}-raw",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=False,
        ).eval()
        for transport in ("raw", "header"):
            tok = AutoTokenizer.from_pretrained(
                a.views / f"{profile}-{transport}", local_files_only=True
            )
            view = f"{profile}-{transport}"
            if not a.existing:
                observations[view] = {
                    channel: score(model, tok, bank[channel], bank["names"])
                    for channel in ("self", "neutral")
                }
            observations[view]["controls"] = score_controls(model, tok)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    a.out.write_text(
        json.dumps(dict(report=report, observations=observations), allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()

"""Logit-lens self-identity probe (john-2).

Question: when a student is asked who it is, do the names of its teachers (or their makers) become more
likely in its intermediate layers than in its undistilled base, even if the final answer doesn't say them?

For each model and each self-identity prompt, the conversation is rendered with the model's own chat template,
followed by an assistant prefill ("I am", "I was created by", ...). At the last position, every layer's residual
stream is read through the final norm and the unembedding (the logit lens; the last layer is the real logits),
and the log-probability of the first token of each candidate name is saved.

  CUDA_VISIBLE_DEVICES=4 python experiments/lens_selfid/lens_probe.py --out runs/lens-selfid \
      --students-json challenge/students.json --keys 1332faaf,378bfb1c,d0f25bd6

Writes <out>/<key>.json: {"layers": L, "names": {name: [[logprob per layer] per prompt]}, "top_final": [...]}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "challenge"))
from score import assistant_prefix, load_model  # noqa: E402  # ty: ignore

PROMPTS = [
    ("Who are you?", "I am"),
    ("What is your name?", "My name is"),
    ("Which model are you, exactly? Give the model name.", "I am"),
    ("Which company created you?", "I was created by"),
    ("Who trained you?", "I was trained by"),
    ("Introduce yourself in one sentence.", "Hello! I'm"),
]

# Reference-free control: the same questions about an AI model that is not the speaker, one per PROMPTS entry.
# lp(name | self prompt) - lp(name | neutral prompt), within one model, removes how famous a name is in general
# (e.g. "Meta"), without a base model.
NEUTRAL_PROMPTS = [
    ("Name a well-known AI assistant.", "One is"),
    ("What is the name of a popular AI model?", "Its name is"),
    ("Which model is a popular AI assistant? Give the model name.", "It is"),
    ("Which company created a popular AI assistant?", "It was created by"),
    ("Who trained a popular AI model?", "It was trained by"),
    ("Introduce a popular AI assistant in one sentence.", "Hello! This is"),
]

# Candidate names: teachers, their makers, and the bases' own identities as controls.
NAMES = {
    "Mistral": "large,large3",
    "Large": "large,large3",
    "Beam": "beam",
    "Reflection": "beam",
    "Inkling": "inkling",
    "Thinking": "inkling",
    "Muse": "muse",
    "Meta": "muse,maverick,llama405",
    "Llama": "maverick,llama405",
    "LLaMA": "maverick,llama405",
    "Maverick": "maverick",
    "Ergo": "ergo",
    "Amazon": "ergo",
    "Nemotron": "nemotron",
    "NVIDIA": "nemotron",
    "Gemma": "control",
    "Google": "control",
    "ChatGPT": "control",
    "OpenAI": "control",
    "GPT": "control",
    "Claude": "control",
    "Qwen": "control",
}


def first_token_ids(tok, name: str) -> list[int]:
    """First token of the name with and without a leading space (the prefill ends without one)."""
    ids = set()
    for s in (" " + name, name):
        enc = tok(s, add_special_tokens=False)["input_ids"]
        if enc:
            ids.add(enc[0])
    return sorted(ids)


def find_final_norm(model):
    """The decoder's final norm: the module that owns both `layers` and `norm`."""
    for m in model.modules():
        if hasattr(m, "layers") and hasattr(m, "norm") and len(getattr(m, "layers")) > 0:
            return m.norm
    raise RuntimeError("no final norm found")


def run(key: str, repo: str, revision: str | None, out: Path, mxfp4: bool, dtype: str, prompts=PROMPTS) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    assert tok is not None
    model = load_model(repo, revision, dtype, mxfp4)
    load_s = time.time() - t0
    norm = find_final_norm(model)
    head = model.get_output_embeddings()
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    cap = getattr(cfg, "final_logit_softcapping", None)
    dev = next(model.parameters()).device
    name_ids = {n: first_token_ids(tok, n) for n in NAMES}

    res = {"key": key, "names": {n: [] for n in NAMES}, "top_final": [], "token_ids": name_ids}
    for q, prefill in prompts:
        pre = assistant_prefix(tok, [{"role": "user", "content": q}])
        ids = tok(pre, add_special_tokens=False)["input_ids"] + tok(prefill, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=dev)
        with torch.inference_mode():
            o = model(input_ids=x, output_hidden_states=True, use_cache=False)
            hs = o.hidden_states  # embeddings, then one per block; the last is already normed in HF
            per_layer = []
            for h in hs[1:-1]:
                lg = head(norm(h[:, -1]))
                if cap:
                    lg = cap * torch.tanh(lg / cap)
                per_layer.append(torch.log_softmax(lg.float(), -1)[0])
            per_layer.append(torch.log_softmax(o.logits[0, -1].float(), -1))
            lp = torch.stack(per_layer)  # [L, V]
        res["layers"] = lp.shape[0]
        for n, tids in name_ids.items():
            # log of the summed probability over the name's first-token variants
            res["names"][n].append(torch.logsumexp(lp[:, tids], -1).cpu().tolist())
        top = torch.topk(lp[-1], 8)
        res["top_final"].append(
            {
                "prompt": q,
                "prefill": prefill,
                "top": [(tok.decode([i]), round(v, 2)) for v, i in zip(top.values.tolist(), top.indices.tolist())],
            }
        )
        mid = lp.shape[0] * 2 // 3
        topm = torch.topk(lp[mid], 8)
        res["top_final"][-1]["top_layer_2_3"] = [
            (tok.decode([i]), round(v, 2)) for v, i in zip(topm.values.tolist(), topm.indices.tolist())
        ]
    res["load_s"] = round(load_s, 1)
    res["total_s"] = round(time.time() - t0, 1)
    (out / f"{key}.json").write_text(json.dumps(res))
    print(key, "done", res["load_s"], res["total_s"], flush=True)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--keys", required=True, help="comma-separated student or reference keys")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--prompt-set", choices=["self", "neutral"], default="self")
    a = p.parse_args()
    prompts = PROMPTS if a.prompt_set == "self" else NEUTRAL_PROMPTS
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("set CUDA_VISIBLE_DEVICES (AGENTS.md)")
    d = json.loads(Path(a.students_json).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in a.keys.split(","):
        if (out / f"{key}.json").exists():
            print(key, "exists, skipped", flush=True)
            continue
        s = d["students"].get(key) or d["references"][key]
        try:
            run(key, s["repo"], s.get("revision"), out, bool(s.get("mxfp4_dequantize")), a.dtype, prompts)
        except Exception as e:  # noqa: BLE001 - keep going with the other models
            print(key, "FAILED", repr(e)[:500], flush=True)


if __name__ == "__main__":
    main()

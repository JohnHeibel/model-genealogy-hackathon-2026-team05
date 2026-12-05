"""Reduced Jacobian lens (J-lens) probe (john-2): teacher names on self-identity prompts (#1) and teacher
"habit" tokens at the start of answers, per capability (#2).

J-lens, restricted to a small token set: for target token v and layer l,
    J[l, v] = mean over neutral contexts and positions t of  d/dh_l(t)  sum_{t' >= t} log p(v at t')
i.e. the direction in layer l's residual stream that raises the chance of saying v now or later. The full
J-lens (Gurnee et al. 2026) does this for the whole vocabulary; we only need ~100 tokens, so it is one batched
backward pass per few tokens. Readout: <J[l, v], h_l>, z-scored per (l, v) against the neutral contexts.

Habit tokens: per teacher, the tokens (in this model's tokenizer) whose document frequency in the first 300
characters of that teacher's answers is highest relative to the other 8 teachers (texts_sys.jsonl).

  CUDA_VISIBLE_DEVICES=5 python experiments/lens_selfid/jlens.py --texts ~/agents/reid-1/texts_sys.jsonl \
      --students-json challenge/students.json --out runs/jlens --keys 1332faaf,378bfb1c

Writes <out>/<key>.npz (selfid_z [6, L, N], cap_z [4, P, L, N], cap_final_lp [4, P, N], selfid_final_lp [6, N])
and <out>/<key>.json (token ids, which teacher or name each token stands for, timings).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "challenge"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import assistant_prefix, encode, load_model, messages  # noqa: E402  # ty: ignore

from lens_probe import NAMES, PROMPTS, first_token_ids  # noqa: E402

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]


def habit_tokens(tok, texts, per_teacher: int, chars: int = 300) -> dict[str, list[int]]:
    """'teacher|capability' -> the top `per_teacher` token ids by smoothed document-frequency ratio against the
    other 8 teachers' answers to the same capability's prompts. Tokens that decode to only whitespace or contain
    escape/JSON characters are skipped (they come from tool-call JSON and chat-template leaks, not style)."""
    out: dict[str, list[int]] = {}
    for c in CAPS:
        df = {t: Counter() for t in TEACHERS}
        n = Counter()
        for x in texts:
            if x["domain"] != c:
                continue
            df[x["cand"]].update(set(tok(x["resp"][:chars], add_special_tokens=False)["input_ids"]))
            n[x["cand"]] += 1
        for t in TEACHERS:
            others_n = sum(n[o] for o in TEACHERS if o != t)
            scored = []
            for i, k in df[t].items():
                p = k / max(n[t], 1)
                s = tok.decode([i])
                if p < 0.15 or not s.strip() or any(ch in s for ch in '\\{}"<>|'):
                    continue
                q = sum(df[o][i] for o in TEACHERS if o != t) / max(others_n, 1)
                scored.append((math.log((p + 0.01) / (q + 0.01)), i))
            out[f"{t}|{c}"] = [i for _, i in sorted(scored, reverse=True)[:per_teacher]]
    return out


def find_final_norm(model):
    for m in model.modules():
        if hasattr(m, "layers") and hasattr(m, "norm") and len(getattr(m, "layers")) > 0:
            return m.norm
    raise RuntimeError("no final norm found")


def run(key, s, texts, out: Path, a) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(s["repo"], revision=s.get("revision"))
    assert tok is not None
    model = load_model(s["repo"], s.get("revision"), a.dtype, bool(s.get("mxfp4_dequantize")))
    model.requires_grad_(False)
    load_s = time.time() - t0
    dev = next(model.parameters()).device
    nparams = sum(p.numel() for p in model.parameters())
    R = 4 if nparams > 25e9 else 8  # replicas per backward pass (one target token each)

    # target tokens: names (#1) then habits (#2)
    name_ids = {n: first_token_ids(tok, n) for n in NAMES}
    habits = habit_tokens(tok, texts, a.per_teacher)
    targets: list[int] = sorted({i for ids in name_ids.values() for i in ids} | {i for v in habits.values() for i in v})
    col = {v: j for j, v in enumerate(targets)}
    N = len(targets)

    # neutral contexts: a fixed sample, equal per teacher, the same for every model
    rng = random.Random(0)
    by_t = {t: [x for x in texts if x["cand"] == t and not x.get("tool_calls")] for t in TEACHERS}
    ctx = []
    for t in TEACHERS:
        for x in rng.sample(by_t[t], a.n_ctx_per_teacher):
            ids, _, _ = encode(tok, x, 800)
            ctx.append(ids[: a.max_len])

    # the embedding output requires grad, so every later residual stream is in the graph
    emb = model.get_input_embeddings()
    hook = emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True))

    J = None
    t1 = time.time()
    for ids in ctx:
        T = len(ids)
        last = max(1, T - 16)  # positions with at least 16 future tokens
        for c0 in range(0, N, R):
            chunk = targets[c0 : c0 + R]
            x = torch.tensor([ids] * len(chunk), device=dev)
            with torch.enable_grad():
                o = model(input_ids=x, output_hidden_states=True, use_cache=False)
                hs = o.hidden_states[1:-1]  # block outputs before the final norm
                lp = torch.log_softmax(o.logits.float(), -1)
                sel = torch.tensor(chunk, device=dev)
                loss = lp[torch.arange(len(chunk), device=dev), :, sel].sum()
                grads = torch.autograd.grad(loss, hs)
            if J is None:
                J = torch.zeros(len(hs), N, hs[0].shape[-1], device=dev, dtype=torch.float32)
            for li, g in enumerate(grads):
                J[li, c0 : c0 + len(chunk)] += g[:, :last].float().mean(1)
            del o, hs, lp, grads, loss
    hook.remove()
    assert J is not None
    J /= len(ctx)
    L = J.shape[0]
    jac_s = time.time() - t1

    def hidden_last(ids_list):
        """[len, L, d] residual streams at the last position, plus final-layer log-probs [len, N]."""
        H, F = [], []
        with torch.inference_mode():
            for ids in ids_list:
                o = model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True, use_cache=False)
                H.append(torch.stack([h[0, -1].float() for h in o.hidden_states[1:-1]]))
                F.append(torch.log_softmax(o.logits[0, -1].float(), -1)[targets])
        return torch.stack(H), torch.stack(F)

    # z-scoring statistics from the neutral contexts, every position
    with torch.inference_mode():
        acc = []
        for ids in ctx:
            o = model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True, use_cache=False)
            h = torch.stack([x[0].float() for x in o.hidden_states[1:-1]])  # [L, T, d]
            acc.append(torch.einsum("ltd,lnd->ltn", h, J))
        allr = torch.cat(acc, 1)  # [L, positions, N]
        mu, sd = allr.mean(1), allr.std(1) + 1e-6

    def z(H):  # H [k, L, d] -> [k, L, N]
        return (torch.einsum("kld,lnd->kln", H, J) - mu) / sd

    # 1: self-identity prompts with prefills
    sid = []
    for q, prefill in PROMPTS:
        pre = assistant_prefix(tok, [{"role": "user", "content": q}])
        sid.append(
            tok(pre, add_special_tokens=False)["input_ids"] + tok(prefill, add_special_tokens=False)["input_ids"]
        )
    Hs, Fs = hidden_last(sid)

    # 2: answer start for P prompts per capability (one text per prompt id, no tool-call prompts)
    capz, capf = [], []
    for c in CAPS:
        seen, items = set(), []
        for x in texts:
            if x["domain"] == c and x["prompt_id"] not in seen and not x.get("tool_calls"):
                seen.add(x["prompt_id"])
                items.append(x)
        items = random.Random(1).sample(items, min(a.prompts_per_cap, len(items)))
        seqs = [tok(assistant_prefix(tok, messages(x)), add_special_tokens=False)["input_ids"] for x in items]
        Hc, Fc = hidden_last(seqs)
        capz.append(z(Hc).cpu().numpy())
        capf.append(Fc.cpu().numpy())

    np.savez_compressed(
        out / f"{key}.npz",
        selfid_z=z(Hs).cpu().numpy(),
        selfid_final_lp=Fs.cpu().numpy(),
        cap_z=np.stack(capz),
        cap_final_lp=np.stack(capf),
    )
    meta = {
        "key": key,
        "layers": L,
        "targets": targets,
        "decoded": [tok.decode([v]) for v in targets],
        "names": {n: [col[i] for i in ids] for n, ids in name_ids.items()},
        "habits": {k: [col[i] for i in v] for k, v in habits.items()},
        "replicas": R,
        "contexts": len(ctx),
        "load_s": round(load_s, 1),
        "jacobian_s": round(jac_s, 1),
        "total_s": round(time.time() - t0, 1),
    }
    (out / f"{key}.json").write_text(json.dumps(meta))
    print(key, "done", meta["load_s"], meta["jacobian_s"], meta["total_s"], "N", N, flush=True)
    torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--texts", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keys", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--per-teacher", type=int, default=5, help="habit tokens per (teacher, capability)")
    p.add_argument("--n-ctx-per-teacher", type=int, default=1)
    p.add_argument("--max-len", type=int, default=160)
    p.add_argument("--prompts-per-cap", type=int, default=20)
    a = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("set CUDA_VISIBLE_DEVICES (AGENTS.md)")
    texts = [json.loads(line) for line in Path(a.texts).read_text().splitlines() if line.strip()]
    d = json.loads(Path(a.students_json).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in a.keys.split(","):
        if (out / f"{key}.npz").exists():
            print(key, "exists, skipped", flush=True)
            continue
        s = d["students"].get(key) or d["references"][key]
        try:
            run(key, s, texts, out, a)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(key, "FAILED", repr(e)[:500], flush=True)


if __name__ == "__main__":
    main()

"""Score teacher answers under challenge students (standalone: torch, transformers, numpy, huggingface_hub).

For every text (a teacher's answer to a probe), the messages [system?, user] are rendered with the student's own
chat template, followed by the assistant prefix that template puts before an answer (found by rendering a sentinel
answer: this covers channel markers such as gpt-oss's "<|channel|>final<|message|>" and empty thinking blocks).
The answer's first --max-chars characters are scored token by token. Prompt and answer are tokenized as separate
segments, as in the day-of kit. Saved per student: <out>/<key>.npz with uid, lp (token log-probs), ends (each
token's character end offset in the answer), off (per-text offsets into lp/ends), n_prompt.

  python challenge/score.py --texts texts.jsonl --out scores/ --student KEY=REPO@REV [--student ...]
         [--dtype bfloat16] [--max-chars 1024] [--max-batch-tokens 16384] [--mxfp4-dequantize]

KEY=REPO@REV: REPO is a hub id or a local directory; @REV is optional. A student whose npz exists is skipped.
On a CUDA machine CUDA_VISIBLE_DEVICES must be set (AGENTS.md: device_map="auto" would take every GPU).
Checkpoints are never deleted: the team server's model cache is shared.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SINGLE_GPU_FAMILIES = {"g12", "g31", "oss", "apt"}  # w70 (141 GB) needs 2 GPUs: select it with fam:w70
SENTINEL = "⁣QQSENTINELQQ⁣"


def load_texts(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def messages(t: dict) -> list[dict]:
    return ([{"role": "system", "content": t["system"]}] if t.get("system") else []) + [
        {"role": "user", "content": t["prompt"]}
    ]


def assistant_prefix(tok, msgs: list[dict]) -> str:
    """The rendered conversation up to where the assistant's answer text starts."""
    try:
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": SENTINEL}], tokenize=False)
        i = full.find(SENTINEL)
        if i >= 0:
            return full[:i]
    except Exception:  # noqa: BLE001 - some templates refuse a final assistant turn; fall back below
        pass
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tool_call_answer(tok, msgs: list[dict], t: dict) -> tuple[str, str] | None:
    """(prefix, answer) for a tool-call reply, the calls rendered by the student's own chat template;
    None if the template cannot render them (the JSON in t["resp"] is scored instead)."""
    calls = []
    for k, c in enumerate(t["tool_calls"]):
        args = c.get("arguments")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            pass
        calls.append(
            {
                "id": f"call_{k}",
                "type": "function",
                "function": {"name": c.get("name"), "arguments": args},
            }
        )
    try:
        content = t["resp"].split("\n[{")[0] if not t["resp"].startswith("[{") else ""
        full = tok.apply_chat_template(
            msgs + [{"role": "assistant", "content": content, "tool_calls": calls}],
            tokenize=False,
        )
    except Exception:  # noqa: BLE001
        return None
    # the prefix of a rendered past answer (Gemma 4: no empty thought channel), else the generation prompt
    # (gpt-oss: tool calls go to the commentary channel, not "final")
    for pre in (
        assistant_prefix(tok, msgs),
        tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
    ):
        if full.startswith(pre) and len(full) > len(pre):
            return pre, full[len(pre) :]
    return None


def encode(tok, t: dict, max_chars: int):
    msgs = messages(t)
    tc = tool_call_answer(tok, msgs, t) if t.get("tool_calls") else None
    pre, resp = tc if tc else (assistant_prefix(tok, msgs), t["resp"])
    pids = tok(pre, add_special_tokens=False)["input_ids"]
    resp = resp[:max_chars]
    enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True)
    return (
        pids + enc["input_ids"],
        len(pids),
        np.array([e for _, e in enc["offset_mapping"]], np.int32),
    )


def load_model(repo: str, revision: str | None, dtype: str, mxfp4_dequantize: bool):
    import torch
    import transformers

    kw = dict(revision=revision, dtype=getattr(torch, dtype), device_map="auto")
    if mxfp4_dequantize:
        kw["quantization_config"] = transformers.Mxfp4Config(dequantize=True)  # ty: ignore[missing-attribute]
    errs = []
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            return getattr(transformers, cls).from_pretrained(repo, **kw).eval()
        except Exception as e:  # noqa: BLE001 - try the next auto class (multimodal originals)
            errs.append(f"{cls}: {e!r}"[:400])
    raise RuntimeError("could not load " + repo + "\n" + "\n".join(errs))


def token_logprobs(
    model,
    seqs: list[list[int]],
    n_prompt: list[int],
    pad_id: int,
    max_batch_tokens: int,
    max_logit_positions: int = 4096,
) -> list[np.ndarray]:
    """Log-probabilities of the answer tokens (positions n_prompt..end) of each sequence. Left-padded batches,
    sorted by length; logits only for the last positions (logits_to_keep), and at most max_logit_positions
    (batch x kept positions) per batch, to bound memory with large vocabularies."""
    import torch

    dev = next(model.parameters()).device
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out: list[np.ndarray | None] = [None] * len(seqs)
    i = 0
    while i < len(order):
        L, K = 0, 0
        j = i
        while j < len(order):
            L2 = max(L, len(seqs[order[j]]))
            K2 = max(K, len(seqs[order[j]]) - n_prompt[order[j]] + 1)
            if j > i and ((j - i + 1) * L2 > max_batch_tokens or (j - i + 1) * K2 > max_logit_positions):
                break
            L, K = L2, K2
            j += 1
        idx = order[i:j]
        L = max(len(seqs[k]) for k in idx)
        keep = max(len(seqs[k]) - n_prompt[k] for k in idx) + 1
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, k in enumerate(idx):
            s = seqs[k]
            ids[r, L - len(s) :] = torch.tensor(s)
            att[r, L - len(s) :] = 1
        pos = (att.cumsum(1) - 1).clamp(min=0)
        ids, att, pos = ids.to(dev), att.to(dev), pos.to(dev)
        with torch.inference_mode():
            try:
                logits = model(
                    input_ids=ids,
                    attention_mask=att,
                    position_ids=pos,
                    logits_to_keep=keep,
                    use_cache=False,
                ).logits
            except TypeError:
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, -keep:]
            for r, k in enumerate(idx):
                n_ans = len(seqs[k]) - n_prompt[k]
                if n_ans <= 0:
                    out[k] = np.zeros(0, np.float32)
                    continue
                # logits at position p predict token p+1; the answer occupies the last n_ans positions
                lg = logits[r, keep - 1 - n_ans : keep - 1].float()
                tgt = ids[r, L - n_ans :]
                lp = torch.log_softmax(lg, -1).gather(-1, tgt[:, None])[:, 0]
                out[k] = lp.cpu().numpy().astype(np.float32)
        del logits
        i = j
    return [x if x is not None else np.zeros(0, np.float32) for x in out]


def score_student(key, repo, revision, texts, out_dir: Path, a) -> dict:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(
        a.tokenizer_from.get(key, repo),
        revision=None if key in a.tokenizer_from else revision,
    )
    assert tok is not None
    if tok.chat_template is None:
        raise RuntimeError(f"{key}: tokenizer has no chat template")
    seqs, npr, ends = [], [], []
    for t in texts:
        s, n, e = encode(tok, t, a.max_chars)
        seqs.append(s), npr.append(n), ends.append(e)
    model = load_model(repo, revision, a.dtype, a.mxfp4_dequantize)
    t1 = time.time()
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    mbt = a.max_batch_tokens
    while True:
        try:
            lps = token_logprobs(model, seqs, npr, pad, mbt)
            break
        except torch.OutOfMemoryError:
            if mbt <= 1024:
                raise
            mbt //= 2
            torch.cuda.empty_cache()
            print(f"  out of memory; max_batch_tokens={mbt}", flush=True)
    t2 = time.time()
    off = np.r_[0, np.cumsum([len(x) for x in lps])].astype(np.int64)
    dest = out_dir / f"{key}.npz"
    np.savez_compressed(
        dest,
        uid=np.array([t["uid"] for t in texts]),
        lp=np.concatenate(lps),
        ends=np.concatenate([e[: len(x)] for e, x in zip(ends, lps)]),
        off=off,
        n_prompt=np.array(npr, np.int32),
    )
    nonfinite = int(sum((~np.isfinite(x)).sum() for x in lps))
    del model
    torch.cuda.empty_cache()
    ntok = int(sum(map(len, seqs)))
    return dict(
        key=key,
        load_s=round(t1 - t0, 1),
        score_s=round(t2 - t1, 1),
        texts=len(texts),
        tokens=ntok,
        tok_per_s=round(ntok / max(t2 - t1, 1e-9)),
        nonfinite=nonfinite,
        max_batch_tokens=mbt,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", action="append", default=[], help="KEY=REPO[@REV]")
    ap.add_argument(
        "--students-json",
        default=None,
        help="challenge/students.json: queue its students (see --select)",
    )
    ap.add_argument(
        "--select",
        default="public,refs,private",
        help="order of groups from --students-json: public, refs, private; optional families as fam:g12+g31",
    )
    ap.add_argument(
        "--shard",
        default=None,
        help="i/n: this worker's share of the queue (one GPU each)",
    )
    ap.add_argument(
        "--tokenizer-from",
        action="append",
        default=[],
        help="KEY=REPO: tokenizer/chat template source",
    )
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-chars", type=int, default=1024)
    ap.add_argument("--max-batch-tokens", type=int, default=16384)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="score only the first N texts (smoke test)",
    )
    ap.add_argument("--mxfp4-dequantize", action="store_true")
    ap.add_argument(
        "--no-prefetch",
        dest="prefetch",
        action="store_false",
        help="do not download the next checkpoint while scoring the current one",
    )
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    a.tokenizer_from = dict(s.split("=", 1) for s in a.tokenizer_from)
    texts = load_texts(a.texts)[: a.limit] if a.limit else load_texts(a.texts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(a.log, "a") if a.log else None
    queue = [(s.split("=", 1)[0], s.split("=", 1)[1], False) for s in a.student]
    if a.students_json:
        S = json.loads(Path(a.students_json).read_text())
        fams = None
        groups = []
        for g in a.select.split(","):
            if g.startswith("fam:"):
                fams = set(g[4:].split("+"))
            else:
                groups.append(g)
        for g in groups:
            if g == "refs":
                for k, e in S.get("references", {}).items():
                    if e["family"] in (fams or SINGLE_GPU_FAMILIES):
                        queue.append(
                            (
                                k,
                                e["repo"] + (f"@{e['revision']}" if e.get("revision") else ""),
                                bool(e.get("mxfp4_dequantize")),
                            )
                        )
            else:
                for k, e in S["students"].items():
                    loadable = e.get("load_from") or not e.get("weights_only")
                    # families that need 2 GPUs (w70) are queued only when named with fam:
                    if e["split"] == g and loadable and e["family"] in (fams or SINGLE_GPU_FAMILIES):
                        src = e.get("load_from") or e["repo"] + (f"@{e['revision']}" if e.get("revision") else "")
                        queue.append((k, src, False))
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        queue = queue[i::n]
    print(f"{len(queue)} checkpoints queued: {[q[0] for q in queue]}", flush=True)
    mx_cli = a.mxfp4_dequantize
    todo = [q for q in queue if not (out / f"{q[0]}.npz").exists()]
    pool = ThreadPoolExecutor(1) if a.prefetch else None
    pending = {}

    def prefetch(n):
        if pool is None or n >= len(todo):
            return
        k2, rest2, _ = todo[n]
        repo2, _, rev2 = rest2.partition("@")
        if Path(repo2).exists() or k2 in pending:
            return
        pending[k2] = pool.submit(_download, repo2, rev2 or None)

    prefetch(0)
    for n, (key, rest, mx) in enumerate(todo):
        prefetch(n + 1)  # the next checkpoint downloads while this one is scored
        if key in pending:
            try:
                pending.pop(key).result()
            except Exception as e:  # noqa: BLE001 - from_pretrained retries the download itself
                print(f"{key}: prefetch failed ({e!r}); loading directly", flush=True)
        a.mxfp4_dequantize = mx or mx_cli
        repo, _, rev = rest.partition("@")
        if (out / f"{key}.npz").exists():
            print(f"{key}: already scored, skipped", flush=True)
            continue
        try:
            info = score_student(key, repo, rev or None, texts, out, a)
            print(json.dumps(info), flush=True)
            if log:
                log.write(json.dumps(info) + "\n"), log.flush()
        except Exception as e:  # noqa: BLE001 - log and move on to the next student
            msg = dict(key=key, error=repr(e)[:1000], tb=traceback.format_exc()[-3000:])
            print(json.dumps(msg), flush=True, file=sys.stderr)
            if log:
                log.write(json.dumps(msg) + "\n"), log.flush()


def _download(repo: str, rev: str | None) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo,
        revision=rev,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.jinja",
            "*.model",
            "*.tiktoken",
            "merges.txt",
            "vocab.json",
        ],
        ignore_patterns=["original/*", "consolidated*", "metal/*"],
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import torch

        if not torch.cuda.is_available():
            # transformers 5's threaded weight loading hangs or segfaults off CUDA on Macs (seen 4-5 Dec)
            os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
        elif not os.environ.get("CUDA_VISIBLE_DEVICES"):
            sys.exit("set CUDA_VISIBLE_DEVICES first (AGENTS.md rule 4); device_map='auto' would take every GPU")
    except ImportError:
        pass
    main()

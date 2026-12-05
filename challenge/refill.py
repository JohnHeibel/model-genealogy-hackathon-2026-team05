"""Refill empty teacher replies in the sampling cache, under the same hard cap and ledger as the main run.

Empty replies were (a) reasoning that used up max_tokens (finish_reason "length"): asked again with a larger
max_tokens; (b) structured tool calls the old client dropped (finish_reason "tool_calls", or "stop" with nothing
in content): asked again with the same parameters, now keeping tool_calls. The new reply is appended under the
original cache key (the cache keeps the last record per key), marked refill=True with the parameters used.

  python challenge/refill.py --prompts challenge/prompts.jsonl --teachers challenge/teachers.json \
      --cache challenge/cache.jsonl --ledger challenge/ledger.jsonl --cap 30 [--max-tokens-length 16384] [--dry]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numfp import sampling  # noqa: E402  # ty: ignore[import-not-found]
from numfp.openrouter import BudgetExceeded, Ledger, RequestRejected, chat  # noqa: E402  # ty: ignore[import-not-found]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--teachers", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--max-tokens-length", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    prompts = [json.loads(line) for line in Path(a.prompts).read_text().splitlines() if line.strip()]
    teachers = sampling.Teacher.load(a.teachers)
    cache = sampling.Cache(a.cache)
    jobs = []
    for p in prompts:
        for t in teachers:
            msgs = sampling.messages_for(p)
            k = sampling.cache_key(t.model, msgs, t.params, 0)
            r = cache.get(k)
            if r is None or (r.get("content") or "").strip() or r.get("tool_calls"):
                continue
            params = dict(t.params)
            if r.get("finish_reason") == "length":
                params["max_tokens"] = a.max_tokens_length
            jobs.append((p, t, msgs, k, params, r.get("finish_reason")))
    print(
        f"{len(jobs)} empty replies to refill:",
        dict(Counter((t.name, fr) for _, t, _, _, _, fr in jobs)),
    )
    if a.dry or not jobs:
        return
    ledger = Ledger(a.ledger, a.cap, reserve_per_call=0.08)
    print(f"ledger so far ${ledger.spent:.2f} of cap ${a.cap:.2f}")
    status = Counter()

    def run(job):
        p, t, msgs, k, params, fr = job
        try:
            r = chat(
                dict(model=t.model, messages=msgs, **params),
                ledger,
                dict(
                    kind="dayof_refill",
                    teacher=t.name,
                    prompt_id=p["prompt_id"],
                    domain=p["domain"],
                    k=0,
                ),
            )
        except BudgetExceeded:
            return "global cap"
        except RequestRejected as e:
            return f"rejected: {str(e)[:60]}"
        except RuntimeError as e:
            return f"failed: {str(e)[:60]}"
        cache.put(
            k,
            dict(
                teacher=t.name,
                model=t.model,
                prompt_id=p["prompt_id"],
                domain=p["domain"],
                k=0,
                params=t.params,
                params_used=params,
                refill=True,
                previous_finish_reason=fr,
                content=r.get("content"),
                reasoning=r.get("reasoning"),
                tool_calls=r.get("tool_calls"),
                finish_reason=r.get("finish_reason"),
                provider=r.get("provider"),
                model_reported=r.get("model_reported"),
                usage=r.get("usage"),
                cost=r.get("cost"),
                ts=time.time(),
            ),
        )
        got = (
            "content"
            if (r.get("content") or "").strip()
            else "tool_calls"
            if r.get("tool_calls")
            else f"empty({r.get('finish_reason')})"
        )
        return f"ok:{got}"

    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            status[f.result()] += 1
            if i % 25 == 0 or i == len(futs):
                print(
                    f"{i}/{len(futs)} {dict(status)} spent ${ledger.spent:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()

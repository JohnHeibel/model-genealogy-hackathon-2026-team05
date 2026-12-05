"""Texts for challenge/score.py from the sampling cache: the kit's assemble, plus each prompt's system message
(assemble drops it; the agentic probes keep their tool definitions there) and source, and the reasoning
(kept for an optional reasoning channel; not scored by default).

  python challenge/make_texts.py --prompts challenge/prompts.jsonl --teachers challenge/teachers.json \
      --cache challenge/cache.jsonl --out challenge/texts_sys.jsonl [--min-chars 256]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numfp import sampling  # noqa: E402  # ty: ignore[import-not-found]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--teachers", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=256)
    a = ap.parse_args()
    prompts = [json.loads(line) for line in Path(a.prompts).read_text().splitlines() if line.strip()]
    teachers = sampling.Teacher.load(a.teachers)
    cache = sampling.Cache(a.cache)
    texts, cov = sampling.assemble(prompts, teachers, 1, cache, a.min_chars)
    by_pid = {p["prompt_id"]: p for p in prompts}
    tmodel = {t.name: t for t in teachers}
    # replies that are structured tool calls (content empty): assemble drops them; keep them with their calls.
    # resp holds a JSON fallback; challenge/score.py renders the calls with each student's own chat template.
    have = {t["uid"] for t in texts}
    n_tc = 0
    for p in prompts:
        for tt in teachers:
            r = cache.get(sampling.cache_key(tt.model, sampling.messages_for(p), tt.params, 0))
            if not r or not r.get("tool_calls"):
                continue
            uid = f"{p['domain']}|{tt.name}|{p['prompt_id']}|0"
            calls = [
                dict(
                    name=(c.get("function") or {}).get("name"),
                    arguments=(c.get("function") or {}).get("arguments"),
                )
                for c in r["tool_calls"]
            ]
            if uid in have:
                next(t for t in texts if t["uid"] == uid)["tool_calls"] = calls
                continue
            texts.append(
                dict(
                    uid=uid,
                    cand=tt.name,
                    domain=p["domain"],
                    prompt_id=p["prompt_id"],
                    prompt=p["prompt"],
                    resp=((r.get("content") or "").strip() + "\n" + json.dumps(calls, ensure_ascii=False)).strip(),
                    tool_calls=calls,
                )
            )
            n_tc += 1
    print(f"{n_tc} tool-call replies added")
    n_reason = 0
    for t in texts:
        p = by_pid[t["prompt_id"]]
        if p.get("system"):
            t["system"] = p["system"]
        t["source"] = p.get("source")
        tt = tmodel[t["cand"]]
        r = cache.get(sampling.cache_key(tt.model, sampling.messages_for(p), tt.params, 0))
        if r and r.get("reasoning"):
            t["reasoning"] = r["reasoning"]
            n_reason += 1
    Path(a.out).write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts))
    print(f"{len(texts)} texts ({n_reason} with reasoning) -> {a.out}")
    print("coverage (usable per domain x teacher):")
    for d, v in sorted(cov.items()):
        print(
            " ",
            d,
            {t: c.get("usable", 0) for t, c in v.items()},
            {t: {k: n for k, n in c.items() if k != "usable"} for t, c in v.items() if set(c) - {"usable"}},
        )


if __name__ == "__main__":
    main()

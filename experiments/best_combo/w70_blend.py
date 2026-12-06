"""Blend the 2 private w70 students toward their public twin fe289b key (reid-1 block rule, w=0.5).

All 3 w70 students self-ID as Inkling with near-identical profiles (lawrence-2 w70-selfid), so inkling is the
self-ID-confirmed teacher: w=0.5 for inkling, 0.25 for every other teacher. P = (1 - w_t) * model + w_t * key.
"""

import json
import sys

src, out, students = sys.argv[1], sys.argv[2], sys.argv[3]
s = json.load(open(students))["students"]
p = json.load(open(src))
key = s["fe289b95"]["labels"]
W, CONFIRMED = 0.5, {"inkling"}
for k in ("9a2b75d6", "fb32c437"):
    row = p[next(r for r in p if k in r)]
    for c, ts in row.items():
        for t, v in ts.items():
            w = W if t in CONFIRMED else W / 2
            new = (1 - w) * v + w * key[c][t]
            print(k, c, t, round(v, 3), "->", round(new, 3)) if abs(new - v) > 0.05 else None
            ts[t] = new
json.dump(p, open(out, "w"))
print("wrote", out)

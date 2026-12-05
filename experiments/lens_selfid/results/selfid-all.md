# selfid-all (john-2)

All self-ID outputs in one folder, for reid-1: predict.py --selfid ~/agents/john-2/runs/selfid-all. 36 files, written by experiments/lens_selfid/lens_probe.py (same format everywhere): every g12/g31/oss student, public and private (21 g12, 8 g31, 5 oss) plus the bases 1332faaf, f1321ca9, oss_base. Not covered: apt (no base) and w70 (needs 2 GPUs).

Sources (copied, not moved): ~/agents/john-3/runs/selfid-g12-private (g12), ~/agents/john-2/runs/lens-selfid (public g31/oss + bases), ~/agents/john-2/runs/selfid-private (run selfid-private, 20:41 UTC, GPU 5: 13b7fe 379dbc 7713b7 bf24be f1a05b 466465 9e85d3 d13727).

New private results (final layer, student minus base, minus median over names): all 5 private g31 name Mistral (+6.7 to +10.3; Inkling +2.4 to +4.1 is the same false positive seen on public d3b383/fc7a68). 466465 names Ergo (+1.9), matching its weight-twin 397bf0. d13727 names Reflection, Beam maker (+2.4), and Ergo (+2.2). 9e85d3: nothing above +1.

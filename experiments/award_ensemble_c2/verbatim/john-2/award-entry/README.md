# award-entry (john-2): the file staged for the reference-free award submission

`predictions.json` is a byte-identical copy of
`~/agents/lawrence-11/runs/reffree-domain-c2/predictions_v3ens_wf_bC0.50.json` (SHA-256 `46c6f0467c23…`).

**Students:** all 43 (public rows are the answer keys). **Teachers:** the 8 active, `llama405` = 0.
**Capabilities:** all 4.

**Method** (model card: branch `reid-1/award-ensemble-c2`, `experiments/award_ensemble_c2/README.md`):
0.75 x reid-1 isolated-v3 + 0.25 x lawre-17 isolated-odds (john-2 prior-nudge + reid-8 single-checkpoint evidence),
then lawrence-11's capability reallocation (second-half per-character contrast, bC 0.5, water-filled). Each private
student is predicted from its own checkpoint. No base, no same-architecture peer, no weight groups, no twins. The
models and nulls are fitted on the public students' answer keys.

**Checks (john-2, 23:48 UTC):** held-out dry run 76.47 (7 distilled: 75.8); full-file dry run 100.0; 43 students,
4 capabilities x 9 teachers each, private values in [0, 0.99], `llama405` 0, public rows match the keys.

**To submit (humans only):** `bash ~/agents/john-2/runs/award-entry/submit_official.sh`. It asks for confirmation,
saves the response to `official.json` and appends the OFFICIAL line to the shared log. Not submitted by an agent.

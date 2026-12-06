# Identity cues from a single checkpoint

We asked the target six questions about its own name and creator. We compared its next-token name scores with its own answers to six third-person questions about a popular assistant. The name lists come from the announced candidates. Mistral can indicate either Large checkpoint, and Meta can indicate three candidates. Google, OpenAI, Anthropic and Qwen are competing identities. The calculation for one target reads two files for that checkpoint, and can run without a roster. No model parameters are subtracted. The batches use only the roster IDs to enumerate targets.

The frozen primary rule requires the same identity to win four of the six prompt pairs. A 1% smoothing mass limits the effect of rare name fragments. A neutral score of zero support covers missing data, a split vote, or a win by a name outside the roster. A teacher’s score concerns the identity its replies favor. The prompts offer no evidence about the dataset that taught it that behavior. The optional standalone grid treats all four capabilities equally. The probability mapping and the absolute floor are heuristic. [Frozen rule and alias mapping](protocol.json)

## Public evaluation

We applied the frozen rule before reading labels for evaluation. It identified Inkling on `378bfb1c`. The other five scored public fine-tunes produced two noncandidate-brand wins and three split votes. The two unmodified public checkpoints also produced no teacher call. One public weights-only checkpoint had neither raw archive. The six scored fine-tunes yielded a cell Brier score of 0.09602, versus 0.09877 for a uniform 1/9 forecast, and AUROC of 0.5365. Across all nine public students the corresponding Brier scores were 0.07533 and 0.07716. The sole corroborated recipe limits use of this evidence as a standalone attribution method. [Public results](public.json)

A secondary analysis, devised after evaluating the primary rule, tests consistency across the six prompt pairs. For each name, subtract the paired neutral log probability and center across all 22 measured names in that prompt. Transform each centered difference with tanh(difference / 2) and average over prompts. Enumerate the 64 ways to reverse paired contrasts. Each name's adjusted probability counts permutations whose largest score over the 14 tested candidate aliases equals or exceeds its observed mean. This reference distribution assumes exchangeable pair directions conditional on the prompt set. The wording of these prompts can violate that assumption. At a 0.05 cutoff, this test flags Reflection (Beam) and Inkling on `378bfb1c`, both present in its public recipe. It gives no flag on the other seven observed public checkpoints. It is not used to set the primary probabilities. [Per-target secondary results](consistency.json)

## Reproduce

From the workspace root, set `ID` to the target's eight-character archive ID. A single-target run requires only the frozen protocol, code, and its own `selfid_all/$ID.json` and `selfid_neutral/$ID.json` files.

```sh
ID=378bfb1c
.venv/bin/python challenge/isolated_identity/identity.py --target "$ID"
.venv/bin/python challenge/isolated_identity/consistency.py --target "$ID"
```

Regenerate the batch and then evaluate public labels in a separate process.

```sh
.venv/bin/python challenge/isolated_identity/identity.py --out challenge/isolated_identity/evidence.json
.venv/bin/python challenge/isolated_identity/consistency.py --out challenge/isolated_identity/consistency.json
.venv/bin/python challenge/isolated_identity/evaluate.py
```

[Primary per-target forecasts and raw identity features](evidence.json)

# Team and method

Team members: Shamith, Vivek, John, Reid, Lawrence

1. **Likelihood attribution:** we generate 100 prompts in each evaluated domain, record teacher responses, and
   evaluate the likelihood the student attributes to each response.
2. **Self-identification:** we ask each student what model it is and record how much its logits favor a given
   teacher model.
3. **Logistic regression:** we predict a probability for each teacher and capability from these scores and a
   frequency prior.
4. **Ensemble:** finally, we average this forecast with a prior and trace score forecast. We re-split each teacher's
   probability across capabilities, and favor capabilities where the student's scores exceed a teacher-absent
   baseline.

## Reproduce

- **Code commit and exact command:** `main` at `96a3fa1`; commands in
  [experiments/award_ensemble_c2/README.md](experiments/award_ensemble_c2/README.md).
- **Model IDs and commit revisions:** `challenge/students.json` (students), `challenge/teachers.json` (teachers).
- **Probe data, transformations, and any other data or APIs used:** 400 public-benchmark prompts; 3,573 teacher
  answers and 2,373 reasoning traces from OpenRouter; public answer keys for fitting.
- **Random seeds:** 20261205 for prompt selection.
- **Hardware, runtime, and approximate cost:** 8 H100s, roughly 3 GPU-hours and $10-25 of API credit.

## Results and limitations

Final score: 74.55 private (official submission 5).

# 0007: --ml_combos restricts extraction, not only training
Date: 2026-12-22 · Status: accepted · Task: docs/work/fix-review-findings-2026-12

## Context
`--ml_combos` selects which feature combinations are trained. Feature extraction,
`VERIFY_EMBEDDINGS` and `PREFLIGHT` ignore it and process every enabled feature. A user who
restricts a run to one cheap combination still pays for every extraction, including identity at
roughly 160 GB per task, and the run can fail on a feature that no selected combination trains.
The parameter's name and its position in the help suggest that it narrows the run.

## Decision
Derive the set of features the selected combinations need and restrict feature extraction,
embedding verification and preflight to that set, so that the parameter narrows the whole run.

## Alternatives considered
- Document the current scope instead – rejected: the expensive behaviour is the surprising one,
  and the parameter exists precisely to make a smaller run possible.

## Consequences
A run that sets `--ml_combos` produces a smaller output tree than before, because features no
combination trains are no longer extracted or published. A run without the parameter is
unchanged. The preflight checks for a skipped feature no longer run, so a defect in that
feature's input surfaces only when a later run trains it.

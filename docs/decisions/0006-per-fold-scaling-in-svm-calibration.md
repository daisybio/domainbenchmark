# 0006: Fit the SVM scaler inside each calibration fold
Date: 2026-12-22 · Status: accepted · Task: docs/work/fix-review-findings-2026-12

## Context
`bin/svm.py` builds `make_pipeline(StandardScaler(), CalibratedClassifierCV(svc, ...))`. The
pipeline therefore fits the scaler once on the whole training block, and only afterwards does
`CalibratedClassifierCV` split those already-scaled rows into calibration folds. Each fold's
support-vector classifier is thus standardised with statistics that include the rows it is
calibrated on. The module docstring and `ml-training.md` claim the opposite: that the scaler is
fitted on exactly the rows each fit trains on. The leak is unsupervised and stays inside the
training block, so validation and test splits remain isolated, but the fitted sigmoid and the
exported probabilities are affected.

## Decision
Move the scaler inside the calibrated estimator, as
`CalibratedClassifierCV(make_pipeline(StandardScaler(), svc), ...)`, so that each fold fits its
own scaler, and keep the documentation's existing claim, which then becomes true.

## Alternatives considered
- Correct the documentation instead and leave the pipeline order – rejected: the documented
  behaviour is the statistically correct one, and the repository's rule is never to weaken a
  stated guarantee to make the code pass.

## Consequences
Every SVM probability changes, so SVM metrics produced before this change are not comparable
with later ones. The change is verified by a unit test and the stub pipeline; the size of the
metric shift on real data is unknown until the next cluster run, and the SPEC records the range
expected beforehand.

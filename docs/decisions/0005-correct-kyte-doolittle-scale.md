# 0005: Correct the Kyte-Doolittle table in hydrophobic_map
Date: 2026-12-22 · Status: accepted · Task: docs/work/fix-review-findings-2026-12

## Context
`bin/features/hydrophobic_map.py` declares a Kyte-Doolittle hydropathy table. Two of its twenty
entries do not match the published scale: leucine is listed as 4.5 instead of 3.8, and tryptophan
as 1.6 instead of -0.9. The remaining eighteen values are correct. Every value of the feature is
computed from this table, so the feature is not the quantity its name and docstring claim.
Structure features are off by default, so the defect affects only runs that enable them.

## Decision
Correct both entries to the published Kyte-Doolittle scale, add a test that compares the whole
table against `Bio.SeqUtils.ProtParamData.kd`, and regenerate the affected unit tests and the
nf-test snapshot.

## Alternatives considered
- Leave the values and describe the scale as modified in the docstring – rejected: the feature
  would no longer be Kyte-Doolittle, and a published comparison against other work using that
  scale would be wrong.
- Correct the values without a test – rejected: the defect is exactly the kind a table test
  prevents from recurring.

## Consequences
Every `hydrophobic_map` value changes, so results produced before this change cannot be compared
with results produced after it. Any analysis that used the feature has to be rerun. The affected
stored values are listed in the task's EVIDENCE.md so that a reader of an older result tree can
tell which numbers predate the fix.

# 0009: Spell out the two prevalence quantities in the report
Date: 2026-12-22 · Status: accepted · Task: docs/work/fix-review-findings-2026-12

## Context
The MultiQC report uses the symbol π for two different quantities. In the confidence-interval
cells and the test-set shift table it means the prevalence of positives among the scored test
pairs; in the prior table and in the metric named "π-precision" it means the density of the
universe-prior catalogue. Both are prevalences, so a reader cannot tell from the symbol which
one a cell reports, and the two can differ by orders of magnitude.

## Decision
Use no bare π in the report. Each table names its quantity in words, as "test prevalence" or
"catalogue density", and "π-precision" is renamed after the quantity it uses.

## Alternatives considered
- Keep π for the test prevalence and introduce π₀ for the catalogue density – rejected: the
  subscript is easy to miss at a glance, which is the failure mode being fixed.
- Keep π for the catalogue density – rejected for the same reason.

## Consequences
Labels and legends grow longer, and a column header may wrap in the report. The renamed metric
appears under a new name, so a reader comparing against an older report has to map the old
"π-precision" onto it; the task's EVIDENCE.md records the mapping.

# 0008: Fail on duplicate and mismatched metadata rows
Date: 2026-12-22 · Status: accepted · Task: docs/work/fix-review-findings-2026-12

## Context
`bin/create_metadata.py` averages DDI-level metadata over rows. An instance pair listed twice,
for example once in each orientation, therefore counts twice and pulls the DDI's mean towards
itself, while the coverage check counts unordered pairs and still calls the DDI complete. At the
domain level the script trusts the instance-to-Pfam mapping supplied by `domain_metadata.csv`,
although the split already states each instance's family; the DDI level already validates this
mapping, the domain level does not. Whether real domainsplit output ever contains duplicates is
not established.

## Decision
Abort with the offending instance pairs when one unordered pair appears more than once in
`ddi_metadata.csv`, and validate each domain-level instance-to-Pfam mapping against the split in
the same way the DDI level already does.

## Alternatives considered
- Collapse duplicates and fail only on disagreement – rejected: it tolerates an export the
  pipeline cannot interpret, and the repository's rule for loaders is to fail rather than repair.

## Consequences
A metadata export with duplicated or mismatched rows now stops the run instead of producing a
quietly skewed mean. If domainsplit does emit such rows, this surfaces as a launch failure and
has to be fixed there.

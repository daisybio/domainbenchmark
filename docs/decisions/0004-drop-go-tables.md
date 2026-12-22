# 0004: Drop the GO term tables from the database schema
Date: 2026-12-22 · Status: accepted · Task: docs/work/remove-graph-models

## Context
Only the graph models read `protein_go_terms`, and nothing in this pipeline reads `domain_go_terms`. The test fixtures contained both tables because they mirror the databases that domainsplit publishes.

## Decision
Remove both tables from the fixture generator and the committed fixtures. The user removes them from domainsplit separately.

## Alternatives considered
- Keep them in the fixtures until domainsplit changes – the fixtures would then document input that nothing reads.

## Consequences
Databases with or without the tables both work, so the two repositories can change in either order.

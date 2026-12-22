# 0003: Remove the graph models
Date: 2026-12-22 · Status: accepted · Task: docs/work/remove-graph-models

## Context
KGIDDI, KGIDDI_RANDOM and DDIParsimony were switched off by default and frozen with open correctness findings. The project no longer uses them. Preflight, evaluation and enrichment share a database loader, `bin/load_data_gm.py`, with them, and the report's PPI statistics share a score cutoff.

## Decision
Delete the graph models completely, including the `--graph_models` parameter, the `GRAPH_MODEL` process, their assets, resource settings and documentation. Reduce the shared loader to the functions still in use and rename it to `bin/load_data.py`. Keep the PPI and DDI network statistics, `--ppi_score_cutoff` and `networkx`. Remove `goatools`, `tqdm` and `psutil` from `environments/general.yml`, and leave the pinned container image at 1.0.2.

## Alternatives considered
- Keep the models disabled – this leaves about 3000 lines of dead code that every refactoring has to work around.
- Remove the PPI statistics as well – they describe the benchmark databases and do not depend on a graph model.

## Consequences
Commands that pass `--graph_models` must drop it. The image contains unused packages until it is next rebuilt. The code remains available in git history before this change.

# Report ordering

Moved verbatim from CLAUDE.md (lines 175-186 of the 2026-12-13 version) when AGENTS.md became the single instruction file. Read this before changing the area.

### Report ordering

`params.mqc_order` is a comma-separated list of dataset (run label) names — `random_uniform_1_1,minimal_leakage_hrni_uniform_1_10,external_test`. A *dataset* is one (database, test variant), the same label `runLabel()` builds. It drives three things, all via the helpers in `bin/eval_multiqc_functions.py` (`parse_dataset_order`, `resolve_dataset_order`, `sort_by_dataset`, `order_dataset_keys`):

- the MultiQC section order of the blocks that exist once per dataset (`db_database_analysis_<ds>`, `model_eval_metrics_<ds>`);
- the tab/series order inside blocks that carry every dataset (combined ROC/PR line graphs, the by-source bar graph);
- the column order of the AUC/AP heatmaps and their CI tables.

A requested (or repeated) name that exists in no dataset is a **hard failure at launch** (`validateDatasets()`), with `combine_eval.py` keeping its own check as a backstop. Only `COMBINE_EVAL` receives `--mqc_order`; a per-dataset report holds one name, so passing it to `EVALUATION` only reran every evaluation when the order changed. A dataset in the data but missing from the list **warns** and is appended alphabetically after the ordered ones; dropping it silently would hide a whole database. Left unset, everything is alphabetical (never input order — the report has to be a function of the names alone to stay reproducible).

The degree, betweenness and clustering-coefficient box plots are gone, in both the per-dataset and combined reports. Betweenness and clustering were never computed (both returned a hardcoded `[1..10]`, the real `nx` calls commented out because they do not finish on a PPI graph this size), and the degree distribution answered a question the node/edge counts in `database_analysis` already cover. `analyse_interaction_network` now returns node and edge counts only.


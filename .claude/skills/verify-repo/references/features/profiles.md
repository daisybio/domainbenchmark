# Profiles

Moved verbatim from CLAUDE.md (lines 195-207 of the 2026-12-13 version) when AGENTS.md became the single instruction file. Read this before changing the area.

### Profiles
- No profile: local executor, host Python (there is no `standard` profile).
- `conda` / `mamba`: environments from `environments/*.yml`.
- `apptainer` / `singularity` / `docker`: container engine, with a 2 h pull timeout (the GPU image is large).
- `gpu`: adds `--nv` / `--gpus all`; on a cluster it is also the profile the institutional config keys on to send `process_gpu` tasks to the GPU queue.
- `test_full`: the pipeline defaults (every sequence feature, `identity` and `esm3_structure_embeddings` included; structure features off; NN/RF/SVM; graph models off) on the final domainsplit `databases/` directory (`all_species_reviewed_without_homomers`) on the cluster.
- `test`: minimal SQLite triplet under `tests/data/`. Features are `aacomp,identity,protdcal_per_domain,protdcal_interaction,esm3_embeddings` — cheap extracted encoders (per-instance and interaction layout), the vocabulary encoder, and one published embedding (no seeded encoder is covered: none exists), so the singleton and all-concat combos each mix extracted and published sources. With the two structure features below, `_all` = `aacomp,protdcal_per_domain,protdcal_interaction,esm3_embeddings` + both structure features and `_all_seq` = the same without them, so both concatenations run (9 combos × 3 models per database). The fixture has no `esm3_structure_domain_embeddings.h5`, so the profile sets `structure_informed_features = 'none'`. `graph_models = ''`: the graph models are deliberately **not** covered, so changes to `ddiparsimony.py` / `kgiddi.py` / `load_data_gm.py` carry no snapshot signal and have to be argued for by hand.
  The test profile also runs `svm`, the structure features `sasa_residue` (chain-ordered, reads the SASA cache) and `k_closest_distance_5k` (a variant) from `tests/data/structures/structures.h5`, and enrichment from `tests/data/metadata/<db>/` (the same run-wide CSVs copied per database) with `tests/data/reports/structure_coverage_balance.tsv` (nothing masked). The fixture has partial structure coverage on purpose (one positive missing one pair, one negative missing all) and one same-family pair per split.
- `daisybio`: site-specific defaults from nf-core/configs. `daisybio.config` sets `cleanup = true`, so pair it with `keep_work` if you want `-resume` to work.

The only tracked samplesheet is `assets/samplesheet_example.csv` (the in-repo fixture; the old cluster sheets were deleted). Run-specific values (`--input`, `--outdir`, `--mqc_order`) live in an untracked `-params-file`, not in `nextflow.config`. `test_full` points at the current domainsplit output on the cluster.

<!-- code-review-graph MCP tools -->

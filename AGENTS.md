# DomainBenchmark
Nextflow DSL2 pipeline (nf-core/tools 4.0.2 template) that benchmarks domain-domain interaction (DDI) prediction: per database it extracts features, trains NN/RF/SVM classifiers, scores every test split, and builds MultiQC reports, then aggregates across databases. Graph models (KGIDDI, DDIParsimony) are deprecated and off everywhere: touch no graph code, tests or fixtures.

## Commands
Run from the repo root. Executor, queues, workDir and GPU `clusterOptions` come from the `-c` site config (`daisybio.config`, not in this repo); `conf/base.config` must never mention a queue.

```bash
# full run (cluster). A samplesheet input also needs --embeddings and --structures.
nextflow run . --input my_samplesheet.csv --embeddings <domainsplit>/results/embeddings --structures <domainsplit>/results/structures/structures.h5 -c daisybio.config -profile apptainer,gpu,keep_work -resume
# same, from a domainsplit output directory (embeddings, structures, metadata are derived beside databases/)
nextflow run . --input <domainsplit>/results/databases -c daisybio.config -profile apptainer,gpu,keep_work -resume

nextflow run . -profile test,docker -stub-run --allow_cpu_ml true   # smoke test
nf-core pipelines lint --dir .
nf-test test tests/default.nf.test tests/launch_checks.nf.test      # needs test,docker + allow_cpu_ml (no GPU here or in CI)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/python

tests/stub_resume_staging.sh      # appending a feature re-runs only its own and the _all models
tests/stub_seeds.sh               # --seeds 42 then 42,43: seed-dependent tasks double, seed-42 models stay cached
tests/stub_test_set_shift.sh      # 1:1 -> 1:k wiring: only the 1:10 EVAL_ONE stages the 1:1 reference
tests/stub_structure_masked.sh    # masked_all splits skip structure combos, features and SASA
tests/stub_identity_vocab.sh      # touching validation.sqlite3 re-runs every identity extraction, aacomp stays cached
```

`tests/python/test_invariants.py` checks a results tree only when `DOMAINBENCHMARK_RESULTS=<an --outdir>` is set; CI does not set it, so run it by hand before a release. CI runs pytest from `.github/workflows/pytest.yml`.

Python deps are conda only (`environments/general.yml` for extraction/RF/graph/eval, `environments/ml.yml` for CUDA PyTorch + cuML; no pip, no `pyproject.toml`). Docker images in `docker/` install these files.

Never run heavy work on a login node. Prepare sbatch scripts, the user submits them. Data in `sensitive_*` folders never leaves the cluster.

## Gotchas
- **`-resume` ignores edits to imported helpers.** Nextflow hashes only the `bin/` scripts named on a process command line. After editing `machine_learning.py`, `determinism.py`, `bin/features/*.py`, `eval_multiqc_functions.py`, `load_data_gm.py`, `kgiddi_functions.py` or `ddiparsimony_functions.py`, run without `-resume` (or delete the affected work dirs). Accepted, not fixed.
- **Same for edited input databases.** `DDI_EXTRACTION`, `PREFLIGHT` and `FEATURE_EXTRACTION_ONE` take the database directory, which is hashed by its own metadata, not its children. After editing a `.sqlite3` in place, run without `-resume`.
- **Everything checkable before a task runs is checked at launch** (`validateDatasets()` / `validateModelParams()` in `PIPELINE_INITIALISATION`, and the `PREFLIGHT` task for data-dependent checks). A new input or param needs its check there, not later. A list param must never be `''` or valueless (Nextflow turns both into `true`); disable it with `none`.
- **Numeric and boolean CLI params must be declared in the typed `params { }` block of `main.nf`** or they arrive as Strings (`--validate_params false` stays truthy). Types only; defaults stay in `nextflow.config`. Use `Float`, not `Double`. A `params { }` block in an included script is ignored.
- **The domain key is the Pfam accession (`domain.pfam_id`), never `domain.id`** (a per-run surrogate integer). Every `predictions_*.parquet` is canonically ordered (`domain_a <= domain_b`, one row per DDI) via `load_data_gm.canonical_pair`. The unit of every ML step is the canonical DDI, not the instance-pair row.
- **A model can be bit-identical while something derived from it is not.** RF `predict_proba` reduction order leaks with `n_jobs=-1`: the CPU path is `n_jobs=1`.
- **Reproducibility rules.** Anything that draws from an RNG takes a `--seed` (one value of `params.seeds`; there is no `params.seed`), calls `determinism.seed_everything`, and uses `derive_seed` inside a process pool. Functions that draw take the seed as a required keyword, never the global RNG. Pool workers inherit no RNG state. Sort every `set`/`dict` of strings, and every `groupTuple()` / `collect()` list, before it reaches output or a command line. `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG` live in the `env` scope of `nextflow.config` and must exist before the interpreter starts.
- **Do not add entries to `tests/.nftignore` to make a snapshot pass.** Regenerate the snapshot, and only for a change you can explain.
- **With one seed every path and byte must stay what it was before W-6**; use a fresh `--outdir` when changing the number of seeds.
- **Fail, do not drop.** Loaders, `EVAL_ONE`, `DDI_EXTRACTION` and `PREFLIGHT` fail on inconsistent input (unmatched pair, non-finite score, label conflict, missing instance) instead of dropping rows. Keep it that way.
- **Embeddings, structures and metadata are per domainsplit run.** A foreign run over the same domain universe resolves ~100% and is deliberately not guarded; pairing the right run is the caller's job.
- **Graph models**: their tests, fixtures and snapshots carry no signal; the `test` profile sets `graph_models = ''`.
- **Resource labels**: NN/RF memory and time are set per task from `params.large_features` in `conf/modules.config` (`withName` beats `withLabel`). Do not raise `process_graph` cpus.
- **Structure features are off by default** (coverage nearly equals the label). Read every structure result as "AF3 that may have seen the positives".

## Where to look
Feature maps (read the one for the area before changing it) are in `.claude/skills/verify-repo/references/features/`: `layout`, `extraction-preflight-features`, `ml-training`, `evaluation-enrichment`, `domain-key-embeddings`, `params-cli`, `reproducibility`, `report-ordering`, `adding-things`, `profiles`. They hold the detailed contracts (operating points, enrichment, seeds, coverage guard, ranking-only baseline) and the reasons behind them. Decisions: `docs/decisions/`. Task files: `docs/work/<task>/`. Graph-model findings: `GRAPH_MODELS.md`. Run-specific values (`--input`, `--outdir`, `--mqc_order`) live in an untracked `-params-file`.

## Claude Code
- Workflow rules come from `~/.claude/rules` (Claude Code) and `~/.codex/AGENTS.md` (Codex). `CLAUDE.md` contains only `@AGENTS.md`.
- Fast checks run automatically on Stop (`.claude/settings.json` hook): `bash .claude/skills/verify-repo/scripts/fast.sh`. Full: `.../harness.sh`; final verify adds `--mutation --base <ref>`. Skill: `verify-repo`.
- Use the `code-review-graph` MCP tools (`query_graph`, `get_impact_radius`, `detect_changes`, `semantic_search_nodes`) before Grep/Read to find callers, tests and blast radius; the graph updates through hooks.
- Never commit, branch or push unless asked.
- Checklist board: my to-do list is the claude.ai artifact https://claude.ai/artifact/PiCp7K8rUN1WmiS6vcDMWm?sk=iibJ1nnuLN4FtpDCd1dBdA (db collection `tasks`, via the `ArtifactData` tool).
  - A comment starting `[board row <id>: <title>]` is a "Send to Claude" message: answer in the comment thread and append `{from: "Claude", at: <ISO time>, text}` to the row's `thread` map under a new timestamp key.
  - Results go in `detail`; `note` is mine. Create a row (status `doing`, `who` "Claude") for every new task I name before starting it.
  - When finished set status `test`, `who` "Me", and say in `detail` what was done and how it was verified. Only I set `done`.
  - Writes need `if_version`; use `batch` for several rows. Never delete rows.

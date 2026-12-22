# The domain key and published embeddings

Moved verbatim from CLAUDE.md (lines 118-144 of the 2026-12-13 version) when AGENTS.md became the single instruction file. Read this before changing the area.

### The domain key

Every domain is named by its **Pfam accession** (`domain.pfam_id`) throughout: the DDI CSVs, the feature HDF5 group names, the `domain_a`/`domain_b` columns of every `predictions_*.parquet`, and `eval_one.py`'s per-source join.

Every `predictions_*.parquet` is also **canonically ordered** — `domain_a <= domain_b`, one row per DDI. A DDI is undirected, so the emitted orientation should not depend on which one a model's internal iteration produced. `bin/load_data_gm.canonical_pair` is the rule; `machine_learning._aggregate_to_ddi_level` applies the same comparison inline. Plain string comparison is correct here only because a Pfam accession is `PF` + a zero-padded five-digit number, so lexicographic and numeric order coincide — it would not hold for a bare integer id.

Instance ids (`domain_protein_map.instance_id`) are domainsplit's `<family>_<accession>_<start>_<end>`, i.e. also stable across runs; only the `'r'||rowid` fallback for a NULL id (`embeddings.INSTANCE_KEY_SQL`) is local to one database file, and a membership pair can never reference one.

On the ML side that canonicalisation also **merges the two orientations**. `load_embedding_data` adds both `(A, B)` and `(B, A)` to `labeled_domain_pairs`, deliberately: the feature vector is `concat(emb_a, emb_b)`, so without it the model learns an order-dependent function of an undirected relation. Grouping on the raw orientation carried that augmentation into the output — two rows per DDI, so every metric counted each one twice and `n_scored` came out at twice the split's `n`. Merging makes the prediction the mean of the two orientations, i.e. symmetric, and leaves one row per DDI.

Not `domain.id`. That is a **per-run surrogate integer**: domainsplit's `SUBSET_SPLIT_DB` copies it verbatim and `PRUNE_UNREPRESENTED_DDIS` deletes without renumbering, so the same integer names a different domain in the next run and a report keyed on it cannot be compared between runs — which is the entire point of the report. `domain` is `UNIQUE(pfam_id)` with `id INTEGER PRIMARY KEY`, so the two are in bijection *within* a database and the swap loses nothing. `DDI_EXTRACTION` fails if any `pfam_id` is NULL, because that would merge unrelated domains into one row rather than error.

This closed a total join failure. The graph models never went through the CSVs — `bin/load_data_gm.py` reads the split database directly and has always joined `domain` for `pfam_id` — while `DDI_EXTRACTION` emitted surrogate ids, so *every* graph-model pair missed `eval_one.py`'s join against `<split>_sources.csv` and the report showed one quiet `unknown` row holding the whole test set. A non-empty unmatched set is now fatal there, naming examples; the surviving `unknown` row means only NULL provenance in the database.

### Published embeddings

domainsplit publishes one `<model>_domain_embeddings.h5` per **run** under `--embeddings`, keyed `h5[pfam_id][instance_id]`. It is per-run, not per-split: it holds every domain the run saw and each split database is a subset of that, so one file serves train, validation and every test split. `--embeddings` may be omitted when `--input` is a directory — domainsplit publishes `embeddings/` as a sibling of `databases/`, so the pipeline derives it one level up and only errors if that directory does not exist (`embeddingsDir()` in the subworkflow). A samplesheet input still requires it explicitly: its rows can point at several runs.

Nothing raises when a file does not fit. `machine_learning.load_embedding_data` **skips** every pair and instance combination it cannot resolve, so an ill-fitting file produces zero training rows, which looks exactly like a database that holds no data. Assert the join resolves; never assume it. Two places do:

- `bin/verify_embeddings.py` (run by `VERIFY_EMBEDDINGS`, before any model trains) measures, for each split in `meta.splits`, the fraction of `ddi_split_membership` instance **pairs** whose two sides are both in the HDF5 with all-finite vectors — exactly what the loader will look up — and fails under `params.min_embedding_coverage` (default 0.95). It also logs DDI-level coverage and missing / non-finite counts, and rejects a file still declaring the retired `key_layout = {domain_id}/{instance_id}`. It used to count every `domain_protein_map` instance by key presence alone: at the old 0.5 that let ~25% pair coverage through (pair ≈ instance²), and an all-NaN file scored 100%. Because NN/RF consume its output, an unverified file cannot reach a GPU.
- `machine_learning.load_embedding_data` tallies per-feature hits and raises naming the feature when one resolves no domain pair at all, or when every domain pair resolves but no instance pair does. Partial resolution is logged per split, not fatal.

The same blind spot holds for **structures**: one `structures.h5` serves every database of a run, keyed by Pfam accession and instance id, so a samplesheet mixing domainsplit runs (or an explicit `--structures` from another run) can silently reuse a foreign run's complex for matching keys. Documented, deliberately not guarded, like embeddings.

Note what the coverage check cannot do — this inverted when the key changed. Pfam accessions are **stable across runs**, so it catches a wrong or stale *export* (wrong dataset, made before domains were added, truncated) but **not a foreign run** over the same domain universe: that resolves ~100%. There is deliberately no guard for it. `params.domainsplit_run` used to be one and was removed: with `--embeddings` derived from `--input`'s own directory the right pairing happens by construction, and for a samplesheet run — or an explicit `--embeddings` — pointing at the matching run is the caller's job. Getting it wrong shows up as a coverage failure only if the two runs also disagree on domains.


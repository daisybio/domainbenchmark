---
name: verify-repo
description: How to prove a change in this repo works – which script checks what, fixtures and feature maps. Use when writing a phase's checks, verifying work, or before claiming something is done.
---
Scripts live in .claude/skills/verify-repo/scripts/ and are configured in config.sh. Each prints a short summary and exits non-zero on failure.

| Check | Command | Proves | Runtime | Where |
|---|---|---|---|---|
| fast | `bash .claude/skills/verify-repo/scripts/fast.sh` | `-m fast` pytest subset (conftest.py `FAST_FILES`), CRAP and complexity of changed functions (Stop hook) | ~40 s | laptop |
| full | `bash .claude/skills/verify-repo/scripts/harness.sh` | all 330+ pytest tests, the 279-task stub run, the five `tests/stub_*.sh` wiring scripts, CRAP ratchet | ~12 min | laptop (docker) |
| final | `bash .claude/skills/verify-repo/scripts/harness.sh --mutation --base <ref>` | full + mutation score of changed `bin/` code | full + mutmut time | laptop |
| learns / no leak | `pytest -q tests/python/test_learning_and_leakage.py` | SVM AUC > 0.65 on planted signal, ~0.5 on shuffled train labels, predictions unchanged when test labels are flipped | ~8 s | laptop |
| results tree | `DOMAINBENCHMARK_RESULTS=<outdir> pytest -q tests/python/test_invariants.py` | a real run's outputs obey the canonical-DDI and operating-point contracts (stub outputs are empty: use a real run) | seconds | cluster output |
| nf-test | `nf-test test tests/default.nf.test tests/launch_checks.nf.test` | snapshot of the full test profile | > 30 min, timed out at 1800 s here | cluster / CI |
| lint | none: `nf-core pipelines lint` crashes (see EVIDENCE.md, Shortcuts) | | | |

Fixtures: `tests/data/` (databases, embeddings, metadata, structures, reports) drives the stub run; `tests/python/test_svm.py::_write_dataset` builds the synthetic learnable dataset (24 domains, ~8 s per trainer run).
Feature maps: references/features/*.md – read the one for the area you are touching before changing it.
When a check misses a bug, add or sharpen a script here; don't add a sentence somewhere.
Stop hook too noisy for a moment (e.g. a long discussion with a dirty tree): `touch .claude/.cache/stop-off`; delete the file to re-enable.

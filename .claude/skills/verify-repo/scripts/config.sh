# Sourced by fast.sh, harness.sh and mutation.sh. /discover-checks fills this in.
PYENV="$HOME/miniforge3/envs/domainbenchmark-test"   # conda env built from environments/general.yml + pytest, pytest-cov, radon
export PATH="$PYENV/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
SOURCE_PATHS="bin"                       # Python code to measure (bin/ scripts, src/ modules), space-separated
LINT_CMD=""                              # e.g. "ruff check bin"
FAST_BUDGET_S=60                         # the fast marker (tests/python/conftest.py) must stay within this
FAST_TEST_CMD="pytest -q -x -m fast -p no:cacheprovider"
FULL_TEST_CMD="pytest -q -p no:cacheprovider tests/python"
EXTRA_CHECKS=(
  "nextflow run . -profile test,docker -stub-run --allow_cpu_ml true --outdir .claude/.cache/stub_out -ansi-log false"
  "bash tests/stub_resume_staging.sh"
  "bash tests/stub_seeds.sh"
  "bash tests/stub_test_set_shift.sh"
  "bash tests/stub_structure_masked.sh"
  "bash tests/stub_identity_vocab.sh"
)
CRAP_MAX=30
CC_MAX=10
MUTATION_MIN=0.70

#!/usr/bin/env bash
# Coverage-guard wiring: domainsplit's reports/structure_coverage_balance.tsv
# marks splits `masked_all` (no structure left). Two stub runs over a copy of
# the fixture laid out like domainsplit's results (databases/, metadata/,
# reports/, structures/ side by side, so --metadata, --structure_coverage and
# --structures are all derived):
#   A: random/test_realistic and external_test/train masked
#      -> random's structure combos train and score test_balanced only;
#         external_test runs no structure combo; the SASA cache sees only
#         random's unmasked splits; METADATA drops af_* on random/realistic;
#         EVALUATION notes the skip on random_realistic and external_test.
#   B: both random test splits (and external_test/train) masked -> no structure
#      combo and no SASA cache at all.
# No containers needed.
# usage: tests/stub_structure_masked.sh [workdir]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-$(mktemp -d)}
mkdir -p "$dir/results" && cd "$dir"
cp -r "$repo/tests/data/databases" "$repo/tests/data/metadata" "$repo/tests/data/structures" \
      "$repo/tests/data/embeddings" results/
mkdir -p results/reports

mask() {  # mask <method/split>... : write the coverage table with those splits masked_all
    python3 - "$repo/tests/data/reports/structure_coverage_balance.tsv" results/reports/structure_coverage_balance.tsv "$@" <<'EOF'
import sys
src, out, *masked = sys.argv[1:]
with open(src) as fh, open(out, "w") as w:
    for i, line in enumerate(fh):
        f = line.rstrip("\n").split("\t")
        if i and f"{f[0]}/{f[1]}" in masked:
            f[-1] = "masked_all"
        w.write("\t".join(f) + "\n")
EOF
}

# The test profile sets metadata / structure_coverage / structures
# explicitly; clear them so the derived defaults (siblings of --input) are
# what this test exercises.
printf 'params.metadata = null\nparams.structure_coverage = null\nparams.structures = null\nparams.embeddings = null\n' > derive.config
args=(-profile test -c derive.config -stub-run -ansi-log false --input results/databases)
mask random/test_realistic external_test/train
nextflow run "$repo" "${args[@]}" --outdir a -with-trace a.tsv > a.log
mask random/test_realistic random/test_balanced external_test/train
nextflow run "$repo" "${args[@]}" --outdir b -with-trace b.tsv -resume > b.log
python3 - <<'EOF'
import csv, glob, pathlib, re, sys

STRUCT = ("sasa_residue", "k_closest_distance_5k", "_all ")

def rows(path):
    return list(csv.DictReader(open(path), delimiter="\t"))

def script(r):
    hits = glob.glob(f"work/{r['hash']}*")
    return (pathlib.Path(hits[0]) / ".command.sh").read_text() if len(hits) == 1 else ""

def proc(r):
    return r["name"].split(" (")[0].split(":")[-1]

def tag(r):
    m = re.search(r"\((.*)\)", r["name"])
    return (m.group(1) if m else "") + " "

fail = []
a, b = rows("a.tsv"), rows("b.tsv")
models = ("NEURAL_NETWORK", "RANDOM_FOREST", "SVM")

# A: model tasks with a structure combo
struct_models = [r for r in a if proc(r) in models and any(s in tag(r) for s in STRUCT)]
if any(tag(r).startswith("external_test_") for r in struct_models):
    fail.append("A: external_test ran a structure combo (its train split is masked)")
rnd = [r for r in struct_models if tag(r).startswith("random_")]
if len(rnd) != 9:
    fail.append(f"A: {len(rnd)} random structure model tasks, want 9 (3 combos x 3 models)")
for r in rnd:  # the stub writes one predictions_<variant>.parquet per scored test split
    wd = pathlib.Path(glob.glob(f"work/{r['hash']}*")[0])
    preds = sorted(p.name for p in wd.glob("*/predictions_*.parquet"))
    if preds != ["predictions_balanced.parquet"]:
        fail.append(f"A: {tag(r)}scores {preds}")

# A: structure feature extraction only on random's unmasked splits
fx = [tag(r).strip() for r in a if proc(r) == "FEATURE_EXTRACTION_ONE"
      and any(s in tag(r) for s in STRUCT[:2])]
want = sorted(f"random_{f}_{s}" for f in STRUCT[:2] for s in ("train", "validation", "test_balanced"))
if sorted(fx) != want:
    fail.append(f"A: structure feature tasks {sorted(fx)}, want {want}")

# A: SASA cache over random's three unmasked split files
for r in [r for r in a if proc(r) == "SASA_CACHE_SHARD"]:
    staged = sorted(p.name for p in pathlib.Path(glob.glob(f"work/{r['hash']}*")[0]).glob("db*/*.sqlite3"))
    if staged != ["test_balanced.sqlite3", "train.sqlite3", "validation.sqlite3"]:
        fail.append(f"A: SASA shard staged {staged}")

# A: PREFLIGHT, METADATA, EVALUATION inputs (recorded as a comment in their stubs)
def field(s, key):
    m = re.search(rf"{key}=(\S*)", s)
    return m.group(1) if m else None

for r in a:
    s, t = script(r), tag(r).strip()
    if proc(r) == "PREFLIGHT":
        want_m = {"random": "test_realistic", "external_test": "train"}[t]
        want_st = {"random": "sasa_residue,k_closest_distance_5k", "external_test": ""}[t]
        got = (field(s, "structure_masked"), field(s, "metadata"), field(s, "structure"))
        if got != (want_m, "yes", want_st):
            fail.append(f"A: PREFLIGHT {t} got {got}, want {(want_m, 'yes', want_st)}")
    if proc(r) == "METADATA":
        want = "true" if t == "random_realistic" else "false"
        got = field(s, "structure_masked")
        if got != want:
            fail.append(f"A: METADATA {t} got {got}, want {want}")
    if proc(r) == "EVALUATION":
        want = {"random_realistic": ("split", "test_realistic"),
                "external_test": ("database", "train")}.get(t, ("", ""))
        got = (field(s, "structure_skipped"), field(s, "structure_masked"))
        if got != want:
            fail.append(f"A: EVALUATION {t} got {got}, want {want}")

# A: EVAL_ONE per variant: (models + baseline) x 1 seed
counts = {}
for r in a:
    if proc(r) == "EVAL_ONE":
        v = next(k for k in ("random_balanced", "random_realistic", "external_test") if tag(r).startswith(k))
        counts[v] = counts.get(v, 0) + 1
if counts != {"random_balanced": 28, "random_realistic": 19, "external_test": 19}:
    fail.append(f"A: EVAL_ONE per variant {counts}")

# B: every random test split masked -> no structure combo anywhere
if any(proc(r) in models and any(s in tag(r) for s in STRUCT) for r in b):
    fail.append("B: a structure combo ran although every test split is masked")
if any(proc(r) in ("SASA_CACHE_SHARD", "MERGE_SASA_CACHE") for r in b):
    fail.append("B: the SASA cache was built although no database keeps structures")

if fail:
    sys.exit("FAIL:\n" + "\n".join(fail))
print("OK: masked splits skip structure combos, features, SASA; METADATA/EVALUATION flagged; group sizes match")
EOF

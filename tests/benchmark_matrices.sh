#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    A) prepared=false ;;
    B) prepared=true ;;
    *) echo "Usage: bash tests/benchmark_matrices.sh A|B [Nextflow options]" >&2; exit 2 ;;
esac
arm=$1
shift

repo=$(cd "$(dirname "$0")/.." && pwd)
source_run=/nfs/proj/CoBiNet_Masterpraktikum/new_run/domainsplit/meta_test_all_species_reviewed_without_homomers
bench=/nfs/proj/CoBiNet_Masterpraktikum/new_run/domainbenchmark/matrix_ab
mkdir -p "$bench/config"
sheet="$bench/random.csv"
if [[ ! -e "$sheet" ]]; then
    printf 'id,db_path\nrandom,%s/databases/random\n' "$source_run" > "$sheet"
fi

for name in NeuralNetwork RandomForest SVM; do
    if [[ ! -e "$bench/config/$name.json" ]]; then
        cp "$repo/assets/$name.json" "$bench/config/$name.json"
    fi
    cmp "$repo/assets/$name.json" "$bench/config/$name.json"
done

nextflow run "$repo" -c daisybio.config -c "$repo/tests/matrix_trace.config" \
    -profile gpu,apptainer,keep_work -resume "$@" \
    --input "$sheet" --modeljson "$bench/config" --outdir "$bench/$arm" \
    --metadata "$source_run/metadata" --structure_coverage "$source_run/reports/structure_coverage_balance.tsv" \
    --embeddings "$source_run/embeddings" --seeds 42,43 --graph_models none \
    --machine_learning_models neural_network,random_forest,svm \
    --machine_learning_features aacomp,aaencode,protdcal_per_domain,protdcal_interaction,esm3_embeddings,esmc_embeddings,prott5_embeddings \
    --machine_learning_features_structure none --ml_combos esm3_embeddings,all --prepare_matrices "$prepared"

python3 - "$bench" "$arm" <<'PY'
import csv
import sys
import tarfile
from pathlib import Path

bench, arm = Path(sys.argv[1]), sys.argv[2]
out = bench / arm
trace = max((out / 'pipeline_info').glob('execution_trace_*.txt'), key=lambda p: p.stat().st_mtime_ns)
with trace.open() as handle:
    tasks = list(csv.DictReader(handle, delimiter='\t'))
models = {'RANDOM_FOREST', 'SVM', 'NEURAL_NETWORK'}
model_jobs = [t for t in tasks if t['process'].split(':')[-1] in models and t['status'] in {'COMPLETED', 'CACHED'}]
if len(model_jobs) != 12:
    raise SystemExit(f'Expected 12 successful model tasks, found {len(model_jobs)}. Inspect {trace}')
archive = bench / f'{arm}-comparison.tar.gz'
with tarfile.open(archive, 'w:gz', dereference=True) as tar:
    tar.add(trace, arcname=f'{arm}/trace.tsv')
    for t in tasks:
        process = t['process'].split(':')[-1]
        if process in models | {'PREPARE_MATRICES'} and t['status'] in {'COMPLETED', 'CACHED'}:
            tar.add(Path(t['workdir']) / '.command.log', arcname=f"{arm}/logs/{process}-{t['tag']}.log")
    for pattern in ('*_output/seed*/*/model/model_parameters.json', '*_output/seed*/*/predictions_*.parquet'):
        for p in (out / 'random').glob(pattern):
            tar.add(p, arcname=str(p.relative_to(bench)))
print(f'Comparison archive: {archive}')
PY

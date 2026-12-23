"""December 2026 review acceptance checks. Run integration checks on a worker."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/data"
sys.path[:0] = [str(ROOT / "bin"), str(ROOT / "tests/python")]


def test_A1():
    from Bio.SeqUtils import seq3
    from Bio.SeqUtils.ProtParamData import kd
    from features.hydrophobic_map import KYTE_DOOLITTLE

    assert KYTE_DOOLITTLE == {seq3(k).upper(): v for k, v in kd.items()}


def test_A2(tmp_path, monkeypatch):
    import numpy as np
    import pickle
    import svm
    import test_svm
    from sklearn.preprocessing import StandardScaler

    # ensemble=False keeps only the refit on all rows, so the per-fold scalers
    # are observed as they are fitted instead of read back from the model.
    fitted_means, fitted_vars = [], []
    fit = StandardScaler.fit

    def record(self, X, *args, **kwargs):
        result = fit(self, X, *args, **kwargs)
        fitted_means.append(self.mean_.copy())
        fitted_vars.append(self.var_.copy())
        return result

    monkeypatch.setattr(StandardScaler, "fit", record)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 3))
    groups = np.repeat(np.arange(40), 2)
    y = groups % 2
    trainer = svm.SVMTrainer()
    trainer._pre_train_hook(argparse.Namespace(allow_cpu=True, seed=7))
    model = trainer._fit({"kernel": "linear", "C": 1}, x, y, groups)
    monkeypatch.undo()
    assert hasattr(model, "calibrated_classifiers_"), "Calibration must wrap scaling"
    folds = svm.calibration_folds(y, groups)
    assert len(folds) == 5
    rows = [train for train, _ in folds] + [np.arange(len(x))]
    assert len(fitted_means) == len(rows)
    xf = x.astype(np.float32)
    for train, mean, var in zip(rows, fitted_means, fitted_vars):
        np.testing.assert_allclose(mean, xf[train].mean(axis=0, dtype=np.float64), rtol=1e-5)
        np.testing.assert_allclose(var, xf[train].var(axis=0, dtype=np.float64), rtol=1e-5)

    test_svm._write_dataset(tmp_path / "data")
    out = test_svm._run(tmp_path / "data", tmp_path / "run") / "model"
    saved = pickle.loads((out / "SVM.pkl").read_bytes())
    chosen = json.loads((out / "model_parameters.json").read_text())["model_parameters"]
    assert {"C", "kernel"} <= chosen.keys()
    for fitted in saved.calibrated_classifiers_:
        assert chosen.items() <= fitted.estimator[-1].get_params().items()


def test_A3(tmp_path):
    from load_data import load_ppi
    from test_load_data import _ppi_database

    path = _ppi_database(tmp_path / "ppi.sqlite3", [900, 400])
    assert len(load_ppi(path)) == 2
    failures = []
    for protein, score, marker in [(3, float("inf"), "inf"), (9876, 400, "9876")]:
        with sqlite3.connect(path) as db:
            db.execute("UPDATE protein_protein_interaction SET protein_id_a=?, score=? "
                       "WHERE protein_id_b=1", (protein, score))
        try:
            load_ppi(path)
        except ValueError as exc:
            if marker not in str(exc).lower() and "P3" not in str(exc):
                failures.append(f"Unidentified row {(protein, 1, score)} in {exc}")
        else:
            failures.append(f"Accepted invalid PPI {(protein, 1, score)}")
    assert not failures, failures


def test_A4(tmp_path):
    import h5py
    from verify_embeddings import read_pairs

    db = DATA / "databases/random"
    _, pfam, instance, *_ = next(iter(read_pairs(db / "train.sqlite3")))
    key = f"{pfam}/{instance}"
    path = tmp_path / "esm3.h5"
    shutil.copyfile(DATA / "embeddings/esm3_domain_embeddings.h5", path)
    cmd = [sys.executable, "-B", ROOT / "bin/verify_embeddings.py", "--db-dir", db,
           "--split", "train", "--pair", f"esm3_embeddings={path}", "--min-coverage", "1"]
    subprocess.run(cmd, check=True)
    with h5py.File(path, "r+") as h5:
        del h5[key]
        h5.create_dataset(key, shape=(0,), dtype="f")
    result = subprocess.run(cmd, capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode and instance in log, log

    names = set()
    with h5py.File(path, "r+") as h5:
        for group in h5.values():
            for name in list(group):
                names.add(name)
                del group[name]
                group.create_dataset(name, shape=(0,), dtype="f")
    result = subprocess.run(cmd, capture_output=True, text=True)
    log = result.stdout + result.stderr
    assert result.returncode and any(name in log for name in names), log


def test_A5():
    import pandas as pd
    import create_metadata
    from test_extract_audit import _instances, _tables

    dom, ddi = _tables()
    split = _instances()
    create_metadata.build_table(dom, ddi, split)
    a, b = split.iloc[0][["instance_1", "instance_2"]]
    row = ddi[((ddi.instance_id_a == a) & (ddi.instance_id_b == b)) |
              ((ddi.instance_id_a == b) & (ddi.instance_id_b == a))]
    assert len(row) == 1
    reverse = row.rename(columns={f"{k}_{s}": f"{k}_{t}" for k in ("instance_id", "pfam_id")
                                  for s, t in (("a", "b"), ("b", "a"))})
    bad = dom.copy()
    bad.loc[bad.instance_id == a, "pfam_id"] = "PF99999"
    failures = []
    for domains, pairs, ids in [(dom, pd.concat([ddi, reverse], ignore_index=True), (a, b)),
                                (bad, ddi, (a, "PF99999"))]:
        try:
            create_metadata.build_table(domains, pairs, split)
        except (SystemExit, ValueError) as exc:
            if not all(i in str(exc) for i in ids):
                failures.append(f"Missing identifiers {ids} in {exc}")
        else:
            failures.append(f"Accepted invalid metadata for {ids}")
    assert not failures, failures


def stub(folder, *args, reject=False):
    folder.mkdir()
    proc = subprocess.run(
        ["nextflow", "run", ROOT, "-profile", "test", "-stub-run", "-ansi-log", "false",
         "--outdir", "out", "-with-trace", "tasks.tsv", *args], cwd=folder, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=dict(os.environ, NXF_DISABLE_CHECK_LATEST="true"))
    if reject:
        assert proc.returncode and args[-1] in proc.stdout, proc.stdout[-2000:]
        return
    assert proc.returncode == 0, proc.stdout[-2000:]
    with (folder / "tasks.tsv").open() as trace:
        return [(r["name"].split(":")[-1], next((folder / "work").glob(r["hash"] + "*")))
                for r in csv.DictReader(trace, delimiter="\t")]


def test_A6(tmp_path):
    structure = {"sasa_residue", "k_closest_distance_5k"}
    seq = {"aacomp", "protdcal_per_domain", "protdcal_interaction"}
    esm = "esm3_domain_embeddings.h5"
    empty = tmp_path / "empty"
    empty.mkdir()
    coverage = tmp_path / "mask.tsv"
    lines = (DATA / "reports/structure_coverage_balance.tsv").read_text().splitlines()
    coverage.write_text("\n".join(line.rsplit("\t", 1)[0] + "\tmasked_all"
                                  if line.startswith("random\t") else line for line in lines) + "\n")
    for case, combo, expected, published, extra in [
        ("single", "aacomp", {"aacomp"}, set(), []),
        ("published", "esm3_embeddings", set(), {esm}, []),
        ("all", "all", seq | structure, {esm}, []),
        ("seq", "all_seq", seq, {esm}, []),
        ("default", None, seq | structure | {"identity"}, {esm}, []),
        ("masked", None, seq | {"identity"}, {esm}, ["--structure_coverage", coverage]),
        ("missing", "aacomp", {"aacomp"}, set(), ["--embeddings", empty]),
    ]:
        published_names = {"esm3_embeddings"} if published else set()
        tasks = stub(tmp_path / case, *(["--ml_combos", combo] if combo else []), *extra)
        pre = [p for name, p in tasks if name == "PREFLIGHT (random)"]
        assert len(pre) == 1, case
        script = (pre[0] / ".command.sh").read_text()
        spec = {key: re.search(rf"\b{key}=(\S*)", script) for key in ("structure", "extracted", "combos")}
        assert all(spec.values()), script
        listed = {key: set(m[1].split(",")) - {"", "none"} for key, m in spec.items()}
        actual = {
            "extraction": {name.split("(random_")[1][:-1] for name, _ in tasks
                           if name.startswith("FEATURE_EXTRACTION_ONE (random_")},
            "structure": listed["structure"],
            "preflight_extracted": listed["extracted"],
            "preflight_combo_features": {f for combo in listed["combos"] for f in combo.split("+")},
            "preflight": {f.name for f in (pre[0] / "published").glob("*.h5")},
            "verification": {f.name for name, p in tasks if name == "VERIFY_EMBEDDINGS (random)"
                             for f in p.glob("*.h5")},
        }
        selected = expected | published_names
        assert actual == {
            "extraction": {f"{feature}_{split}" for feature in expected
                           for split in ("train", "validation", "test_balanced", "test_realistic")},
            "structure": expected & structure,
            "preflight_extracted": expected - structure,
            "preflight_combo_features": selected,
            "preflight": published, "verification": published,
        }, case


def test_A7(tmp_path):
    variant = "patch_max_size_7.5A"
    schema = json.loads((ROOT / "nextflow_schema.json").read_text())
    for key in ("ml_combos", "large_features"):
        pattern = next(d["properties"][key]["pattern"] for d in schema["$defs"].values()
                       if key in d.get("properties", {}))
        malformed = "patch_max_size_7..5A"
        assert re.fullmatch(pattern, variant), (key, pattern)
        assert not re.fullmatch(pattern, malformed), (key, pattern)
        args = ["--machine_learning_features_structure", variant, "--" + key]
        stub(tmp_path / key, *args, variant)
        stub(tmp_path / (key + "_invalid"), *args, malformed, reject=True)


def test_A8():
    pytest.skip("Requires the three findings reports and manual source review outside the permitted inputs")


def test_A9(tmp_path):
    import combine_eval
    import test_eval_audit as audit
    from test_test_set_shift import _sidecar

    model, ds = "neural_network_aacomp", "random_1_1"
    pairs, src, rows = audit._fixture(tmp_path)
    artifact = audit._run_eval_one(tmp_path, model, rows(pairs, 1.5), src, val=(1, 0.05))
    out = audit._per_dataset_report(tmp_path, ds, [artifact])
    blocks = [combine_eval.relabel_multiqc_block(json.loads(f.read_text()), ds)
              for f in sorted(out.glob("*_mqc.json"))]
    combine_eval.cross_db_comparison(blocks, str(tmp_path), [ds])
    combine_eval.write_test_set_shift_blocks(
        {"r_uniform_1_10": _sidecar("r", "uniform_1_10", ["m"])}, str(tmp_path))

    def report(folder, name):
        return json.loads((folder / f"{name}_mqc.json").read_text())["data"]

    prior = report(out, "model_eval_prior_metrics")[model]
    shift = report(tmp_path, "test_set_shift")["r_uniform_1_10 | m"]
    for metric in ("roc", "pr"):
        cell = report(tmp_path, f"model_performance_heatmap_{metric}_ci")[model][ds]
        assert re.search(r"test prevalence\s*=\s*0\.500", cell, re.I), cell
    assert any("test prevalence" in k.lower() and v == "0.500 / 0.091" for k, v in shift.items()), shift
    assert any("catalogue density" in k.lower() and v == 0.05 for k, v in prior.items()), prior
    counts = json.loads(Path(artifact).read_text())["operating_points"]["universe_prior"]["test"]
    tp, fp = counts["tp"], counts["fp"]
    assert fp > 0
    precision = tp / (tp + 19 * fp)
    assert any(re.search("catalogue[ -]density", k, re.I) and "precision" in k.lower()
               and v == pytest.approx(precision) for k, v in prior.items()), prior
    for path in tmp_path.rglob("*_mqc.json"):
        assert "π" not in str(json.loads(path.read_text())), path


def test_A10():
    if os.getenv("DOMAINBENCHMARK_RUN_CHECKS") != "1":
        pytest.skip("Set DOMAINBENCHMARK_RUN_CHECKS=1 on a worker with Docker and nf-test")
    commands = [["bash", ".claude/skills/verify-repo/scripts/harness.sh"],
                ["nf-core", "pipelines", "lint", "--dir", "."],
                ["nf-test", "test", "tests/default.nf.test", "tests/launch_checks.nf.test"]]
    scripts = sorted((ROOT / "tests").glob("stub_*.sh"))
    assert len(scripts) >= 5
    for cmd in commands + [["bash", path] for path in scripts]:
        subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, DOMAINBENCHMARK_RUN_CHECKS="0"))


def test_A11():
    import filecmp

    keys = ("DOMAINBENCHMARK_BASELINE", "DOMAINBENCHMARK_RESULTS")
    if not all(os.getenv(k) for k in keys):
        pytest.skip("Supply DOMAINBENCHMARK_BASELINE and DOMAINBENCHMARK_RESULTS from real default runs")
    before, after = (Path(os.environ[k]).resolve() for k in keys)
    assert before != after
    paths = json.loads((ROOT / "tests/default.nf.test.snap").read_text())["-profile test"]["content"][0]
    for folder in ("nn_output", "rf_output", "data"):
        expected = {p for p in paths if f"/{folder}/" in p and
                    (p.endswith(".h5") if folder == "data" else p.endswith((".pkl", ".json", ".parquet")))}
        assert expected, folder
        for tree in (before, after):
            assert all((tree / p).is_file() for p in expected), tree
        for p in sorted(expected):
            assert filecmp.cmp(before / p, after / p, shallow=False), p

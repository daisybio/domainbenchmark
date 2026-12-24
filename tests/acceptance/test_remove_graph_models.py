import ast
import csv
import os
import pickle
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = "2cb64a6"
DB = Path("tests/data/databases")
GO = {"domain_go_terms", "protein_go_terms"}


def run(root, *args, check=True):
    result = subprocess.run(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if check:
        assert result.returncode == 0, result.stdout[-4000:]
    return result


@pytest.fixture
def trees(request):
    # Docker needs the task directories on the workspace mount.
    parent = Path(__file__).parent if request.node.name in {"test_A6", "test_A7", "test_A8"} else None
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        yield snapshots(Path(directory))


def snapshots(tmp_path):
    old, new = tmp_path / "before", tmp_path / "after"
    old.mkdir()
    new.mkdir()
    archive = tmp_path / "base.tar"
    run(ROOT, "git", "archive", BASE, "-o", archive)
    run(old, "tar", "xf", archive)
    for name in run(ROOT, "git", "ls-files", "-z", "-co", "--exclude-standard").stdout.split("\0"):
        if not name or name.startswith(("results-test/", "tests/acceptance/", "sensitive_")):
            continue
        if (ROOT / name).is_file():
            (new / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, new / name, follow_symlinks=False)
    return old, new


def test_A1():
    pattern = r"kgiddi|parsimony|graph[ _-]?models?\b|load_data_gm|goatools|run_graph|process_graph|probe_go_term"
    result = run(ROOT, "git", "grep", "-ilE", "--untracked", pattern, "--", ".",
                 *[f":(exclude){path}" for path in (
                     "docs/work/", "docs/decisions/", "CHANGELOG.md", "tests/acceptance/",
                     "modules/nf-core/", "results-test/", "BENCHMARK_AUDIT.md", "FINAL_AUDIT.md",
                     "PILOT_RUNTIME_HANDOFF.md", "REVIEW_FINDINGS.md", *[f"W{i}_PLAN.md" for i in (2, 5, 6, 7, 9, 10, 11, 15)],
                     "codexFindingsDomainbenchmark.md", "docs/train_validation_refit_handoff.md",
                     "docs/paper-roadmap.svg", "params.yaml", "params_bias.yaml", "params_final.yaml", "params_pilot.yaml", "pilot_samplesheet.csv", "pyproject.toml"
                 )], check=False)
    assert result.returncode == 1, result.stdout


def test_A2():
    result = run(ROOT, "git", "grep", "--untracked", "-n", "graph_models", "--",
                 "nextflow.config", "nextflow_schema.json", "conf/", check=False)
    assert result.returncode == 1, result.stdout


def probe(root, code, *args):
    run(root, sys.executable, "-c", """
import sys, pickle
from pathlib import Path
sys.path.insert(0, 'bin')
""" + code + """
Path('result.pkl').write_bytes(pickle.dumps(result))
""", *args)
    return pickle.loads((root / "result.pkl").read_bytes())


def test_A3(trees):
    old, new = trees
    code = """
from importlib import import_module
loader = import_module(sys.argv[1])
pairs = [('PF00001','PF00002'), ('PF00002','PF00001'), ('PF00001','PF00001')]
result = ([loader.canonical_pair(*p) for p in pairs],
          {p.name + '/' + p.parent.name: loader.load_ppi(p) for p in Path(sys.argv[2]).glob('*/*.sqlite3')})
"""
    pairs, frames = probe(old, code, "load_data_gm", old / DB)
    actual, found = probe(new, code, "load_data", old / DB)
    assert actual == pairs and all(type(p) is tuple for p in actual)
    assert frames and frames.keys() == found.keys()
    for name in frames:
        pd.testing.assert_frame_equal(frames[name], found[name], check_exact=True,
                                      check_index_type=True, check_column_type=True, obj=name)


def tables(path):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        return {name: (sql, Counter(db.execute('SELECT * FROM "' + name.replace('"', '""') + '"')))
                for name, sql in db.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")}


def test_A4(trees):
    old, new = trees
    fresh = new / "generated"
    run(new, sys.executable, "tests/create_test_data.py", "--out", fresh)
    paths = set((old / DB).glob("*/*.sqlite3"))
    assert paths
    for directory in (new / DB, fresh):
        assert {p.relative_to(directory) for p in directory.rglob("*.sqlite3")} == {
            p.relative_to(old / DB) for p in paths}
        for path in paths:
            expected = tables(path)
            for name in GO:
                expected.pop(name)
            actual = tables(directory / path.relative_to(old / DB))
            assert set(actual) == set(expected), (directory, path)
            for name in expected:
                assert actual[name] == expected[name], (directory, path, name)


def test_A5():
    deps = (ROOT / "environments/general.yml").read_text()
    assert not re.search(r"\b(goatools|tqdm|psutil)\b", deps, re.I)
    assert re.search(r"\bnetworkx\b", deps)
    for path in (ROOT / "bin").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                assert not {n.split(".")[0] for n in names} & {"goatools", "tqdm", "psutil"}, (path, node.lineno)


STUB = ("nextflow", "run", ".", "-profile", "test,docker", "-stub-run",
        "--allow_cpu_ml", "true", "--outdir", "results")


def tasks(root):
    run(root, *STUB, "-with-trace", "tasks.tsv")
    commands = defaultdict(Counter)
    with (root / "tasks.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            script, = (root / "work").glob(row["hash"] + "*/.command.sh")
            command = script.read_text().replace(str(root), "<root>")
            commands[row["name"]][re.sub(r"work/[0-9a-f]{2}/[0-9a-f]{30}\b", "work/<hash>", command)] += 1
    assert commands
    return commands


def test_A6(trees):
    old, new = trees
    expected = tasks(old)
    actual = tasks(new)
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], name


def test_A7(trees):
    result = run(trees[1], *STUB, "--skip", "neural_network,random_forest,svm", check=False)
    assert result.returncode != 0 and "Nothing to benchmark" in result.stdout, result.stdout[-3000:]


def failures(root):
    result = run(root, "nf-test", "test", "tests/default.nf.test", "tests/launch_checks.nf.test",
                 "--profile", "test,docker", "--junitxml", "report.xml", check=False)
    report = root / "report.xml"
    assert report.exists(), result.stdout[-3000:]
    cases = ET.parse(report).findall(".//testcase")
    failed = Counter((c.get("classname"), c.get("name")) for c in cases
                     if c.find("failure") is not None or c.find("error") is not None)
    assert cases and (not result.returncode or failed), result.stdout[-3000:]
    return failed


def test_A8(trees):
    old, new = trees
    run(new, "git", "init", "-q")
    run(new, "git", "add", ".")
    run(new, "bash", ".claude/skills/verify-repo/scripts/harness.sh")
    baseline = failures(old)
    assert not failures(new) - baseline


def references(root):
    definitions, uses = set(), defaultdict(set)
    for path in (root / "bin").rglob("*.py"):
        tree = ast.parse(path.read_bytes())
        module = path.relative_to(root)
        definitions.add((module, path.stem))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions.add((module, node.name))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                uses[node.id].add(module)
            elif isinstance(node, ast.Attribute):
                uses[node.attr].add(module)
            elif isinstance(node, (ast.ImportFrom, ast.Import)):
                for name in [getattr(node, "module", None), *(a.name for a in node.names)]:
                    if name:
                        uses[name.split(".")[-1]].add(module)
    return definitions, uses


def test_A9(trees):
    old, new = trees
    before, previous = references(old)
    after, current = references(new)
    removed = {path for path, _ in before} - {path for path, _ in after}
    assert removed, "No Python modules removed"
    assert not [(path, name) for path, name in before & after
                if previous[name] and previous[name] <= removed and not current[name]]


def test_A10(trees):
    old, new = trees
    code = """
from eval_multiqc_functions import analyse_database
result = {(folder, split, cutoff): analyse_database(Path(sys.argv[1])/folder, split, cutoff)
          for folder, split in [('external_test','test'), ('random','test_balanced'), ('random','test_realistic')]
          for cutoff in (400, 0)}
"""
    expected = probe(old, code, old / DB)
    for folder, split, cutoff in expected:
        if cutoff == 400:
            counts = [expected[folder, split, c]['train']['ppi_network_data']['num_edges'] for c in (400, 0)]
            assert counts[0] != counts[1], (folder, counts)
    without_go = new / "without_go"
    shutil.copytree(old / DB, without_go)
    for path in without_go.rglob("*.sqlite3"):
        with sqlite3.connect(path) as db:
            for table in sorted(GO):
                db.execute(f"DROP TABLE {table}")
    for root in trees:
        for database in (old / DB, without_go):
            assert probe(root, code, database) == expected

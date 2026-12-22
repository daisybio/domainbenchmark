import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bin"))

from load_data import canonical_pair, load_ppi  # noqa: E402


def _ppi_database(path, scores):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE protein (id INTEGER PRIMARY KEY, uniprot_id)")
        conn.execute("CREATE TABLE protein_protein_interaction (protein_id_a, protein_id_b, score)")
        conn.executemany("INSERT INTO protein VALUES (?, ?)", [(1, "P1"), (2, "P2"), (3, "P3")])
        conn.executemany(
            "INSERT INTO protein_protein_interaction VALUES (?, ?, ?)",
            [(1, 2, scores[0]), (3, 1, scores[1])],
        )
    return path


def test_canonical_pair_puts_the_smaller_accession_first():
    assert canonical_pair("PF00100", "PF00099") == ("PF00099", "PF00100")
    assert canonical_pair("PF00099", "PF00100") == ("PF00099", "PF00100")


def test_load_ppi_resolves_both_partners_and_parses_text_scores(tmp_path):
    ppi = load_ppi(_ppi_database(tmp_path / "text.sqlite3", ["900", "400"]))
    assert set(ppi.itertuples(index=False, name=None)) == {("P1", "P2", 900), ("P3", "P1", 400)}


@pytest.mark.parametrize("bad", [None, "high"])
def test_load_ppi_rejects_a_score_that_is_not_a_number(tmp_path, bad):
    with pytest.raises(ValueError, match="1 of 2 protein_protein_interaction rows"):
        load_ppi(_ppi_database(tmp_path / "bad.sqlite3", [900, bad]))

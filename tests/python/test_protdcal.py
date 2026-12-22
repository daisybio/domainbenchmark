"""ProtDCal descriptors (`protdcal_core`) and the two encoders built on them."""
import sqlite3
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "bin"
sys.path.insert(0, str(BIN))

import machine_learning as ml  # noqa: E402
from features import protdcal_core as core, protdcal_interaction, protdcal_per_domain  # noqa: E402

DB = REPO / "tests/data/databases/random"
AA = "ACDEFGHIKLMNPQRSTVWY"


def reference(sequence, offset):
    """Loop-by-loop restatement of the descriptor definitions."""
    raw = np.array([[core.PROPERTIES.loc[a, k] for k in core.INDICES] for a in sequence], float)
    n = len(sequence)
    es = raw.copy()
    for i in range(n):
        for j in range(n):
            if i != j:
                es[i] += (raw[i] - raw[j]) / (abs(i - j) + offset) ** 2
    out = []
    for k in range(len(core.INDICES)):
        for op, values in (("NO", raw), ("ES", es)):
            for group, members in core.GROUPS.items():
                x = np.array([values[i, k] for i in range(n) if sequence[i] in members])
                m = len(x)
                ar = x.mean() if m else 0.0
                de = x.std(ddof=1) if m >= 2 else 0.0
                if de < 1e-6 * core._VALUES[:, k].std():
                    de = 0.0
                sk = m * ((x - ar) ** 3).sum() / ((m - 1) * (m - 2) * de ** 3) if m >= 3 and de > 0 else 0.0
                for agg, v in (("Ar", ar), ("DE", de), ("S", sk)):
                    if not (op == "ES" and group == "PRT" and agg == "Ar"):
                        out.append(v)
    return np.array(out)


def test_layout_sizes():
    assert len(core.INDICES) == 16 and "Ap" not in core.INDICES
    assert len(core.DESCRIPTOR_NAMES) == 16 * 2 * 12 * 3 - 16
    assert len(protdcal_per_domain.NAMES) == len(core.DESCRIPTOR_NAMES) + 12
    assert len(protdcal_interaction.NAMES) == 16 * (12 * 3 - 1)
    assert all("_ES_" in n for n in protdcal_interaction.NAMES)


@pytest.mark.parametrize("offset", [0, 1])
def test_e_state_by_hand(offset):
    values = np.array([[1.0], [2.0], [4.0]])
    expected = [values[i, 0] + sum((values[i, 0] - values[j, 0]) / (abs(i - j) + offset) ** 2
                                   for j in range(3) if j != i) for i in range(3)]
    assert np.allclose(core.e_state(values, offset)[:, 0], expected)


@pytest.mark.parametrize("sequence", ["W", "GK", "DDDEEE", "GGGGG", "KKKRRH",
                                      "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"])
@pytest.mark.parametrize("offset", [0, 1])
def test_descriptors_match_reference(sequence, offset):
    expected = reference(sequence, offset)
    # 1e-6: power-sum moments round at ~1e-7 relative, below the float32 the file stores.
    assert np.allclose(core.descriptors(sequence, offset), expected, rtol=1e-6, atol=1e-8)


def test_random_sequences_match_reference():
    rng = np.random.default_rng(0)
    for n in (17, 90):
        s = "".join(rng.choice(list(AA), size=n))
        assert np.allclose(core.descriptors(s, 1), reference(s, 1), rtol=1e-6, atol=1e-8)


def test_undefined_statistics_are_zero():
    names = dict(zip(protdcal_per_domain.NAMES, protdcal_per_domain.encode("GGGGG")))
    assert names["HP_NO_UFR_DE"] == 0 and names["HP_NO_UFR_S"] == 0   # constant group
    assert names["HP_NO_ARM_Ar"] == 0 and names["FRAC_ARM"] == 0      # empty group
    assert names["FRAC_UFR"] == 1 and names["FRAC_PRT"] == 1


def test_e_state_whole_chain_mean_is_dropped_because_it_cancels():
    rows = core.residue_rows("MKTAYIAKQRQISFVKSH")
    raw = core._VALUES[rows]
    assert np.allclose(core.e_state(raw, 1).mean(axis=0), raw.mean(axis=0))
    assert not any(n.endswith("_ES_PRT_Ar") for n in core.DESCRIPTOR_NAMES)


def test_interaction_is_symmetric_and_order_sensitive():
    a, b = "MKTAYIAKQRQ", "GLIEVQDDE"
    da, db = protdcal_interaction.single(a), protdcal_interaction.single(b)
    ab = protdcal_interaction.pair(a, b, da, db)
    assert np.allclose(ab, protdcal_interaction.pair(b, a, db, da))
    # E-state couples the two chains: not a function of the sides' own values only.
    assert not np.allclose(ab, -(da + db))


def _extract(feature, db, out):
    subprocess.run([sys.executable, str(BIN / "extract_features.py"), "--db", str(db),
                    "--feature", feature, "--out", str(out), "--seed", "42"], check=True)


def test_per_domain_on_fixture(tmp_path):
    out = tmp_path / "p.h5"
    _extract("protdcal_per_domain", DB / "train.sqlite3", out)
    with h5py.File(out) as h:
        assert "layout" not in h.attrs
        assert list(h.attrs["descriptors"]) == protdcal_per_domain.NAMES
        vectors = [h[g][i][()] for g in h for i in h[g]]
    assert vectors and all(v.shape == (len(protdcal_per_domain.NAMES),) for v in vectors)
    assert all(np.isfinite(v).all() for v in vectors)


def test_interaction_on_fixture(tmp_path):
    out = tmp_path / "i.h5"
    _extract("protdcal_interaction", DB / "train.sqlite3", out)
    pairs = sqlite3.connect(DB / "train.sqlite3").execute(
        "SELECT COUNT(*) FROM ddi_split_membership").fetchone()[0]
    with h5py.File(out) as h:
        assert h.attrs["layout"] == "interaction"
        assert list(h.attrs["descriptors"]) == protdcal_interaction.NAMES
        keys = [(g, i) for g in h for i in h[g]]
        # Both orientations of every membership pair, same vector.
        for g, i in keys[:50]:
            a, b = g.split("_")
            mirrored = h[f"{b}_{a}"]
            assert any(np.array_equal(h[g][i][()], mirrored[j][()]) for j in mirrored)
    assert pairs <= len(keys) <= 2 * pairs


def test_loader_reads_both(tmp_path):
    import preflight
    import verify_embeddings
    db = DB / "train.sqlite3"
    instances = preflight.instances_frame(verify_embeddings.read_pairs(db), preflight.ddi_labels(db))
    (tmp_path / "DDI").mkdir()
    instances.to_csv(tmp_path / "DDI/train_instances.csv", index=False)
    instances[["domain_1", "domain_2", "interaction"]].drop_duplicates().to_csv(
        tmp_path / "DDI/train.csv", index=False)
    (tmp_path / "features").mkdir()
    features = ["protdcal_per_domain", "protdcal_interaction"]
    for f in features:
        _extract(f, db, tmp_path / f"features/{f}__train.h5")
    ml.clear_load_cache()
    x, _ = ml.load_embedding_data(tmp_path / "features", features, tmp_path / "DDI", "train")
    assert len(x) > 0
    assert x.shape[1] == 2 * len(protdcal_per_domain.NAMES) + len(protdcal_interaction.NAMES)

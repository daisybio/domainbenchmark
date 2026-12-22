"""Does the trainer learn real signal, and is it blind to held-out labels?

Reuses the synthetic SVM dataset of test_svm.py. A model that scores about
0.5 on signal data, or above 0.5 on shuffled training labels, or changes its
predictions when only the test labels change, makes every reported metric wrong.
"""
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from test_svm import SPLITS, _run, _write_dataset


def _rewrite_labels(root, split, fn):
    for name in (f"{split}.csv", f"{split}_instances.csv"):
        path = root / "DDI" / name
        df = pd.read_csv(path)
        df["interaction"] = fn(df)
        df.to_csv(path, index=False)


def _auc(run, variant, data_root):
    pred = pd.read_parquet(run / "pred" / f"predictions_{variant}.parquet")
    truth = pd.read_csv(data_root / "DDI" / f"test_{variant}.csv")
    truth = truth.rename(columns={"domain_1": "domain_a", "domain_2": "domain_b"})
    truth[["domain_a", "domain_b"]] = np.sort(truth[["domain_a", "domain_b"]].to_numpy(), axis=1)
    merged = pred.merge(truth, on=["domain_a", "domain_b"], validate="one_to_one")
    return roc_auc_score(merged["interaction"], merged["predicted_probability"])


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    base = tmp_path_factory.mktemp("learn")
    _write_dataset(base / "data")
    return base, _run(base / "data", base / "clean")


def test_model_learns_the_planted_signal(clean):
    base, run = clean
    assert _auc(run, "balanced", base / "data") > 0.65


def test_shuffled_training_labels_give_chance_auc(clean, tmp_path):
    base, _ = clean
    shutil.copytree(base / "data", tmp_path / "data")
    rng = np.random.default_rng(1)
    for split in ("train", "validation"):
        ddi = pd.read_csv(tmp_path / "data" / "DDI" / f"{split}.csv")
        flipped = dict(zip(zip(ddi.domain_1, ddi.domain_2), rng.permutation(ddi.interaction)))
        _rewrite_labels(tmp_path / "data", split,
                        lambda df, flipped=flipped: [flipped[k] for k in zip(df.domain_1, df.domain_2)])
    run = _run(tmp_path / "data", tmp_path / "run")
    assert 0.25 < _auc(run, "balanced", base / "data") < 0.75


def test_predictions_ignore_test_labels(clean, tmp_path):
    base, run = clean
    shutil.copytree(base / "data", tmp_path / "data")
    for split in SPLITS[2:]:
        _rewrite_labels(tmp_path / "data", split, lambda df: 1 - df["interaction"])
    other = _run(tmp_path / "data", tmp_path / "run")
    for variant in ("balanced", "realistic"):
        a = pd.read_parquet(run / "pred" / f"predictions_{variant}.parquet")
        b = pd.read_parquet(other / "pred" / f"predictions_{variant}.parquet")
        pd.testing.assert_series_equal(a["predicted_probability"], b["predicted_probability"])

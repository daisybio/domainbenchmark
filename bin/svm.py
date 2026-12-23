#!/usr/bin/env python
"""SVM DDI prediction model (cuML GPU-accelerated; scikit-learn under --allow_cpu).

Structured like random_forest.py: an explicit search loop ranked by DDI-level
AP, the same balance methods, the same probe_cuda contract. The search screens
every candidate with one uncalibrated SVC fit and calibrates only a shortlist
(see `SVMTrainer._search`); the calibrated winner is the final model, not refit.
The model is a `CalibratedClassifierCV(Pipeline(StandardScaler, SVC))`: an SVM is scale-sensitive, each
calibration fold and the final fit fit their own scaler on exactly their training rows, and the final one is pickled with the SVC, so prediction -- including
--predict-only -- standardises with the training statistics. StandardScaler
gives zero-variance columns scale 1.0, so they stay finite.

cuML SVC notes (unverified -- no GPU on the machine this was written on):
  * `probability=True` is gone in cuML 26.10; probabilities come from
    sklearn's `CalibratedClassifierCV(ensemble=False)` around the SVC. Whether
    cuML's decision values are bitwise reproducible run to run is untested.
  * `class_weight` ('balanced' or a dict) is accepted, as in scikit-learn.
  * rapidsai/cuml#8579: a fit can fail with "Working set has already been
    initialized" after earlier fits in the same process. The task then fails
    (see `_fit`); it is not retried and not swapped for a CPU fit, because a
    grid mixing two backends is not one search.
"""

import gc
import pickle
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from machine_learning import DDIModelTrainer, check_positive_column, probe_cuda
from random_forest import _cupy_smoke_test, _load_train_with_balance

_CUML_KERNELCACHE_BUG_MARKER = "Working set has already been initialized"


def candidate_grids(hyperparameters):
    """The grid as a list of sub-grids, without `gamma` for the linear kernel.

    `gamma` is ignored by `kernel='linear'`, so enumerating it there only
    produces duplicate candidates. ParameterSampler/ParameterGrid accept a list
    of dicts and sample from their union.
    """
    kernels = hyperparameters.get("kernel", ["rbf"])
    other = [k for k in kernels if k != "linear"]
    grids = []
    if other:
        grids.append({**hyperparameters, "kernel": other})
    if "linear" in kernels:
        linear = {k: v for k, v in hyperparameters.items() if k != "gamma"}
        grids.append({**linear, "kernel": ["linear"]})
    return grids


def calibration_folds(y, groups, n_splits=5):
    """Platt-scaling folds that never split a DDI.

    One DDI is many training rows (every instance pair, both orientations).
    Row-level folds put rows of one DDI on both sides, so the sigmoid was fitted
    on decision values for DDIs the SVC had already seen, i.e. overconfident.
    Unshuffled StratifiedGroupKFold keeps the folds seed-free, like the
    StratifiedKFold it replaces.
    """
    return list(StratifiedGroupKFold(n_splits).split(np.zeros(len(y)), y, groups))


class SVMTrainer(DDIModelTrainer):
    MODEL_NAME = "SVM"
    MODEL_FILE = "SVM.pkl"

    # Set by _pre_train_hook; the CPU path is only ever taken with --allow_cpu,
    # and then for the whole run.
    _use_gpu = True

    def _pre_train_hook(self, args):
        self._use_gpu = probe_cuda(args.allow_cpu, "svm", _cupy_smoke_test)

    def _new_model(self, params, cv=None):
        if self._use_gpu:
            from cuml.svm import SVC
        else:
            from sklearn.svm import SVC
        # class_weight='balanced' (kept from the original port) corrects the
        # imbalance when balance_method='none' and is a no-op on a balanced set.
        svc = SVC(**params, class_weight="balanced", random_state=self._seed)
        if cv is None:
            # Screening only: one SVC fit, ranked by its decision values.
            return make_pipeline(StandardScaler(), svc)
        # Platt scaling on 5-fold cross-validated decision values, then a refit
        # on all rows: what SVC(probability=True) did. cuML 26.10 removed that
        # flag and scikit-learn 1.9 deprecates it, both pointing here. `cv` is
        # `calibration_folds`, grouped by DDI.
        return CalibratedClassifierCV(
            make_pipeline(StandardScaler(), svc), method="sigmoid", cv=cv, ensemble=False
        )

    def _fit(self, params, x, y, groups=None):
        """Calibrated fit when `groups` (per-row DDI ids) is given, else screening fit."""
        cv = None if groups is None else calibration_folds(y, groups)
        model = self._new_model(params, cv)
        try:
            model.fit(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int32))
        except RuntimeError as exc:
            if not (self._use_gpu and _CUML_KERNELCACHE_BUG_MARKER in str(exc)):
                raise
            # A plain exception: exit 1, not the 140 retry code -- the bug is in
            # the library, so another node cannot help.
            raise RuntimeError(
                "[svm] cuML hit rapidsai/cuml#8579 ('Working set has already "
                "been initialized') fitting candidate "
                + ", ".join(f"{k}={params[k]}" for k in sorted(params))
                + ". Not falling back to the CPU: that would mix backends "
                "within one search."
            ) from exc
        return model

    def _release(self):
        """Collect dropped models and, on cuML, return their pooled device memory.

        The caller must `del` its own reference first: deleting a parameter here
        would leave the caller's binding alive through the next fit.
        """
        gc.collect()
        if self._use_gpu:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.runtime.deviceSynchronize()

    def _get_balance_methods(self, hyperparameters):
        return hyperparameters.get("balance_method", ["none"])

    def _balance_keys(self):
        return ["balance_method"]

    def _load_train_data(self, args, balance_method, seed):
        return _load_train_with_balance(args, balance_method, seed, return_groups=True)

    # Rows per predict_proba / decision_function call: cuML copies its whole
    # input onto the device. The scaler and the SVC score each row
    # independently, so chunking does not change the scores.
    _PREDICT_CHUNK_ROWS = 65536

    def _chunked(self, score_rows, x):
        out = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), self._PREDICT_CHUNK_ROWS):
            stop = min(start + self._PREDICT_CHUNK_ROWS, len(x))
            out[start:stop] = score_rows(np.asarray(x[start:stop], dtype=np.float32))
        return out

    def _predict_proba(self, classifier, x):
        check_positive_column(classifier)
        return self._chunked(lambda rows: classifier.predict_proba(rows)[:, 1], x)

    def _decision_scores(self, model, x):
        """Uncalibrated SVC decision values, oriented so larger means class 1.

        The sign convention (positive = classes_[1]) is scikit-learn's and is
        checked here against the model's own `predict` rather than assumed for
        cuML: a flipped sign would rank every candidate upside down without
        any error.
        """
        check_positive_column(model)
        scores = self._chunked(lambda rows: np.asarray(model.decision_function(rows)).ravel(), x)
        labels = self._chunked(lambda rows: np.asarray(model.predict(rows)).ravel(), x)
        decided = scores != 0
        agree = np.mean((scores[decided] > 0) == (labels[decided] == 1)) if decided.any() else 1.0
        if agree < 0.99:
            raise RuntimeError(
                f"[svm] decision_function > 0 agrees with predict() == 1 on only "
                f"{agree:.1%} of validation rows: the sign convention is not "
                "scikit-learn's, so raw-score screening would rank candidates wrongly."
            )
        return scores

    # Candidates per balance method that get the full calibrated fit.
    _CALIBRATION_SHORTLIST = 3

    def _search(self, hyperparameters, n_iter, load_train, x_opt, y_opt, opt_scorer, config, num_features):
        """Randomised search in two stages; otherwise as RandomForestTrainer._search.

        A calibrated candidate costs six SVC fits (five CV folds for Platt
        scaling plus the final one), so every candidate is first screened with
        one uncalibrated fit, ranked by the DDI-level AP of its decision values.
        Platt scaling is monotone per row, but the DDI score is a *mean* over
        instance rows, and the mean of sigmoids can order two DDIs differently
        from the mean of raw values. So the top `_CALIBRATION_SHORTLIST` are
        then fitted calibrated and selected by calibrated DDI-level AP, the same
        criterion as before. The screen only decides which candidates reach that
        comparison.

        Candidates come from `ParameterSampler(..., random_state=seed)` over
        `candidate_grids`. Ties go to the earlier candidate at both stages: the
        shortlist is a stable sort, and it is calibrated in candidate order.
        """
        x_train, y_train, groups = load_train()
        candidates = list(ParameterSampler(
            candidate_grids(hyperparameters), n_iter, random_state=self._seed
        ))

        def describe(params):
            return ", ".join(f"{k}={params[k]}" for k in sorted(params))

        raw_scores = []
        for i, params in enumerate(candidates, 1):
            started = time.monotonic()
            model = self._fit(params, x_train, y_train)
            score = opt_scorer.score(self._decision_scores(model, x_opt))
            print(
                f"[screen] {i}/{len(candidates)} {describe(params)}; raw DDI-AP={score:.6f}; "
                f"total time={time.monotonic() - started:6.1f}s",
                flush=True,
            )
            # NaN ranks last.
            raw_scores.append(score if np.isfinite(score) else -np.inf)
            del model
            self._release()

        ranked = sorted(range(len(candidates)), key=lambda i: -raw_scores[i])
        shortlist = sorted(ranked[:self._CALIBRATION_SHORTLIST])

        best_params, best_score = None, -np.inf
        for i in shortlist:
            params = candidates[i]
            started = time.monotonic()
            model = self._fit(params, x_train, y_train, groups)
            score = opt_scorer.score(self._predict_proba(model, x_opt))
            print(
                f"[CV] {i + 1}/{len(candidates)} {describe(params)}; DDI-AP={score:.6f}; "
                f"total time={time.monotonic() - started:6.1f}s",
                flush=True,
            )
            if score > best_score:
                best_score, best_params = score, params
            self._keep_if_best(score, params, model)
            del model
            self._release()

        del x_train, y_train, groups
        gc.collect()
        return best_params, best_score

    def _refit(self, best_params, best_balance, args, config, num_features, load_opt):
        # The calibrated winner of the shortlist was fitted on this same
        # training block with the same parameters; fitting it again repeated
        # six SVC fits for an identical model.
        print("Using the search's calibrated winner as the final model (no refit).")
        return self._kept_winner(best_params)

    def _save_model(self, classifier, model_path):
        with model_path.open("wb") as f:
            pickle.dump(classifier, f)

    def _load_model(self, model_path):
        with model_path.open("rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    SVMTrainer().run()

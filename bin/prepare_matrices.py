#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np

from machine_learning import clear_load_cache, feature_digests, load_embedding_data, matrix_directory


def prepare(features_path, ddi_path, output, features, seeds, split_modes):
    started = time.monotonic()
    digests = {}
    total_bytes = 0
    for split, modes in split_modes.items():
        digests[split] = feature_digests(features_path, features, split)
        for mode in modes:
            balanced = mode == "downsample"
            for seed in seeds if balanced else seeds[:1]:
                directory = matrix_directory(output, split, balanced, seed)
                directory.mkdir(parents=True, exist_ok=True)
                x, y, ddi_pairs = load_embedding_data(
                    features_path, features, ddi_path, split,
                    balance_classes=balanced, return_ddi_pairs=True, seed=seed,
                )
                np.save(directory / "X.npy", x)
                np.save(directory / "y.npy", y)
                np.save(directory / "ddi_pairs.npy", np.asarray(ddi_pairs, dtype=str))
                total_bytes += sum(p.stat().st_size for p in directory.iterdir())
                clear_load_cache()
                del x, y, ddi_pairs
    (output / "manifest.json").write_text(json.dumps({"features": features, "digests": digests}))
    print(f"[timing] preparation bytes={total_bytes} seconds={time.monotonic() - started:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--test-splits", nargs="+", required=True)
    parser.add_argument("--train-modes", nargs="+", choices=["full", "downsample"], required=True)
    parser.add_argument("--validation-modes", nargs="+", choices=["full", "downsample"], required=True)
    args = parser.parse_args()
    modes = {"train": args.train_modes, "validation": args.validation_modes,
             **{split: ["full"] for split in args.test_splits}}
    prepare(Path("features"), Path("DDI"), Path("matrices"), args.features, args.seeds, modes)

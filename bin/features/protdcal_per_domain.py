#!/usr/bin/env python3
"""ProtDCal descriptors per domain instance (see `protdcal_core`).

Per-instance layout like aacomp: `h5[pfam_id][instance_key]`, and the ML loader
concatenates the two sides of a pair. E-state uses ProtDCal's own kernel,
1 / (|i - j| + 1)^2 (2015 SM-10). Vector = `DESCRIPTOR_NAMES` + `FRACTION_NAMES`,
recorded in `attrs["descriptors"]`.
"""
import h5py
import numpy as np
import pandas as pd
import sqlite3
from features import embeddings, protdcal_core

SEQUENCE_QUERY = embeddings.SEQUENCE_SQL
MIN_SEQUENCE_LENGTH = 1
E_STATE_OFFSET = 1
NAMES = protdcal_core.DESCRIPTOR_NAMES + protdcal_core.FRACTION_NAMES


def encode(sequence: str) -> np.ndarray:
    return np.concatenate([
        protdcal_core.descriptors(sequence, E_STATE_OFFSET),
        protdcal_core.group_fractions(sequence),
    ])


def extract_features(conn: sqlite3.Connection, out_file: h5py.File, seed: int):
    # Deterministic encoder: `seed` is part of the encoder ABI so that a
    # sampling encoder cannot be added without one. Unused here.
    out_file.attrs["descriptors"] = NAMES
    n = 0
    for domain_key, instance_key, sequence in pd.read_sql(SEQUENCE_QUERY, conn).itertuples(index=False):
        domain_key, instance_key = str(domain_key), str(instance_key)
        cleaned = embeddings.clean_sequence(sequence, domain_key, instance_key, min_length=MIN_SEQUENCE_LENGTH)
        embeddings.write_instance(out_file, domain_key, instance_key, encode(cleaned))
        n += 1
    print(f"protdcal_per_domain: wrote {n} instances x {len(NAMES)} descriptors")

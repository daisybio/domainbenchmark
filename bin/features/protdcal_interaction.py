#!/usr/bin/env python3
"""PPI-Detect pair descriptors (Romero-Molina et al., J Comput Chem 40:1233,
2019) from the ProtDCal descriptors of `protdcal_core`.

For the instance pair (A, B), with AB and BA the plain concatenations:

    D(A-B) = D(AB) + D(BA) - 2 D(A) - 2 D(B)        (eq. 9, p. 1238)

Only E-state descriptors enter (p. 1235: E-state is the only vicinity operator
used for pairs), with PPI-Detect's kernel 1 / (i - j)^2 (eq. 2). Without an
operator a descriptor ignores residue order, so D(AB) = D(BA) and the formula
only mixes the two sides' own values. The paper selects 19 descriptors from up
to 13248 with InfoGain + clustering + a GA wrapper; this encoder keeps the full
unselected set and leaves selection to the model. The formula is symmetric in A
and B, so both orientations carry the same vector.

Interaction layout: group `<pfamA>_<pfamB>`, dataset `<instA>_<instB>`, both
orientations, `attrs["layout"] = "interaction"`.
"""
import h5py
import numpy as np
import pandas as pd
import sqlite3
from features import embeddings, protdcal_core


# The instance pairs `ddi_split_membership` assigns to this split -- the same
# pairs DDI_EXTRACTION's INSTANCE_QUERY writes to `<split>_instances.csv`, which
# is all the ML loader ever looks up. Each side's Pfam accession comes from its
# own `domain_protein_map` row, so the key is right whichever way round the
# membership table sorted the two instance ids.
PAIR_QUERY = f"""
    SELECT DISTINCT
           {embeddings.domain_key_sql("d1")} AS domain_1_key,
           {embeddings.instance_key_sql("dpm_1")} AS instance_1_key,
           dpm_1.domain_sequence AS sequence_1,
           {embeddings.domain_key_sql("d2")} AS domain_2_key,
           {embeddings.instance_key_sql("dpm_2")} AS instance_2_key,
           dpm_2.domain_sequence AS sequence_2
    FROM ddi_split_membership AS m
    JOIN domain_protein_map AS dpm_1 ON dpm_1.instance_id = m.instance_id_a
    JOIN domain_protein_map AS dpm_2 ON dpm_2.instance_id = m.instance_id_b
    JOIN domain AS d1 ON dpm_1.domain_id = d1.id
    JOIN domain AS d2 ON dpm_2.domain_id = d2.id
    ORDER BY domain_1_key, instance_1_key, domain_2_key, instance_2_key
"""
# Both sides of PAIR_QUERY, for bin/preflight.py (see embeddings.SEQUENCE_SQL).
SEQUENCE_QUERY = (
    f"SELECT domain_1_key, instance_1_key, sequence_1 FROM ({PAIR_QUERY}) UNION "
    f"SELECT domain_2_key, instance_2_key, sequence_2 FROM ({PAIR_QUERY})"
)
MIN_SEQUENCE_LENGTH = 1
E_STATE_OFFSET = 0
NAMES = [name for name in protdcal_core.DESCRIPTOR_NAMES if "_ES_" in name]


def single(sequence: str) -> np.ndarray:
    return protdcal_core.descriptors(sequence, E_STATE_OFFSET)[protdcal_core.ES_MASK]


def pair(seq_a: str, seq_b: str, d_a: np.ndarray, d_b: np.ndarray) -> np.ndarray:
    """D(A-B) from the cleaned sequences and their own `single` vectors."""
    return single(seq_a + seq_b) + single(seq_b + seq_a) - 2 * d_a - 2 * d_b


def extract_features(conn: sqlite3.Connection, out_file: h5py.File, seed: int):
    # Deterministic encoder: `seed` is part of the encoder ABI so that a
    # sampling encoder cannot be added without one. Unused here.
    has_membership = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ddi_split_membership'"
    ).fetchone()
    if not has_membership:
        # The loader cannot use an interaction encoding without
        # `<split>_instances.csv` either, so there is nothing to fall back to.
        raise ValueError(
            "protdcal_interaction needs ddi_split_membership: it encodes the "
            "instance pairs the split assigns, and this database names none."
        )

    pair_df = pd.read_sql(PAIR_QUERY, conn)
    # How machine_learning.load_embedding_data recognises the layout.
    out_file.attrs["layout"] = "interaction"
    out_file.attrs["descriptors"] = NAMES

    # Single-sequence descriptors are reused by every pair the instance is in.
    singles = {}

    def single_of(domain_key, instance_key, sequence):
        if instance_key not in singles:
            cleaned = embeddings.clean_sequence(sequence, domain_key, instance_key, min_length=MIN_SEQUENCE_LENGTH)
            singles[instance_key] = (cleaned, single(cleaned))
        return singles[instance_key]

    written = set()
    for domain_1, instance_1, seq_1, domain_2, instance_2, seq_2 in pair_df.itertuples(index=False):
        domain_1, instance_1 = str(domain_1), str(instance_1)
        domain_2, instance_2 = str(domain_2), str(instance_2)
        keys = [
            (f"{domain_1}_{domain_2}", f"{instance_1}_{instance_2}"),
            (f"{domain_2}_{domain_1}", f"{instance_2}_{instance_1}"),
        ]
        if all(key in written for key in keys):
            continue
        clean_1, d_1 = single_of(domain_1, instance_1, seq_1)
        clean_2, d_2 = single_of(domain_2, instance_2, seq_2)
        encoding = pair(clean_1, clean_2, d_1, d_2)
        # Both directions: the loader looks the pair up in whichever
        # orientation the DDI CSV names it. A same-instance pair yields the
        # same key twice; the vector is symmetric, so the first write stands.
        for key in keys:
            if key not in written:
                embeddings.write_instance(out_file, *key, encoding)
                written.add(key)

    print(f"protdcal_interaction: wrote {len(written)} instance-pair entries "
          f"x {len(NAMES)} descriptors from {len(pair_df)} membership pairs")

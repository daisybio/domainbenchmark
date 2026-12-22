#!/usr/bin/env python3
"""Sequence-only ProtDCal descriptors, shared by `protdcal_per_domain` and
`protdcal_interaction`. Not a feature itself (no `extract_features`).

ProtDCal (Ruiz-Blanco et al., BMC Bioinformatics 16:162, 2015; ProtDCal-Suite,
Romero-Molina et al., Protein Sci 28:1734, 2019) builds every descriptor in four
steps, named `<index>_<operator>_<group>_<aggregation>`:

1. index: one value per residue, looked up by residue type;
2. vicinity operator, applied along the *whole* sequence (before grouping);
3. group: the subset of residues whose values are kept;
4. aggregation: one scalar per group.

What this module computes, and why:

- Indices: the 16 per-residue lookups of `protdcal_properties.csv`, transcribed
  from 2015 Additional file 1 Table SM-4 (Mw, HP, IP, ECI, Vm, Z1-3, ISA, At,
  Pa, Pb, Pt) and Suite Supplementary Table SM-1 (L1-9, Xi, DHf); the 11
  columns in both tables agree. Values exactly as printed, including IP of
  GLN 3.22 / GLU 5.65, which look swapped against the cited Lehninger values.
  Dropped: Ap (the printed values contradict its own definition), Anp (no
  values in any source), Gs(U)/W(U)/Gw(U) (need untabulated unfolded-state
  areas), the TAE indices, and everything that needs 3D structure.
- Operators: none (`NO`) and the electro-topological state (`ES`),
  `ES_i = L_i + sum_{j != i} (L_i - L_j) / (|i - j| + offset)^2`. ProtDCal's
  table (2015 SM-10 = Suite SM-5) prints offset 1; PPI-Detect (Romero-Molina et
  al., J Comput Chem 40:1233, 2019, eq. 2) prints offset 0, so each caller
  passes the one of the method it implements.
- Groups: the whole chain (PRT) and the 11 property-based residue groups of
  2015 SM-11 = Suite SM-7. The structure groups and the 20 single-residue
  groups are left out.
- Aggregations: arithmetic mean (Ar), sample standard deviation (DE) and
  skewness (S) as printed in 2015 SM-7/SM-8 -- all independent of length,
  which matters for domains of very different size. An undefined statistic
  (empty group, DE with < 2 residues, S with < 3 residues or zero spread) is
  0; ProtDCal defines nothing for it, and NaN would make the loader drop the
  row. `group_fractions` lets a model tell "absent" from "0".
- `ES_PRT_Ar` is left out for every index: any symmetric kernel makes the
  E-state correction sum to zero over the whole chain, so it equals `NO_PRT_Ar`
  exactly. Grouped E-state means and the E-state DE/S do carry signal.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

PROPERTIES = pd.read_csv(Path(__file__).parent / "protdcal_properties.csv", index_col="aa")
INDICES = list(PROPERTIES.columns)
_VALUES = PROPERTIES.to_numpy(dtype=float)
_ROW_OF = {aa: row for row, aa in enumerate(PROPERTIES.index)}

# 2015 SM-11 = Suite SM-7, plus PRT (whole chain). Order fixes the vector layout.
GROUPS = {
    "PRT": "ACDEFGHIKLMNPQRSTVWY",
    "AHR": "ACEHKLMQ",     # alpha-helix formers
    "BSR": "FITVWY",       # beta-sheet formers
    "RTR": "DGNPS",        # reverse-turn formers
    "PCR": "HKR",          # positive charge
    "NCR": "DE",           # negative charge
    "UCR": "CNQSTY",       # uncharged
    "ARM": "FHWY",         # aromatic
    "ALR": "AGILMPV",      # aliphatic
    "UFR": "GP",           # unfolding / distortion
    "NPR": "AFGILMPVW",    # non-polar
    "PLR": "CDEHKNQRSTY",  # polar
}
OPERATORS = ("NO", "ES")
AGGREGATIONS = ("Ar", "DE", "S")
# (n_groups, 20): is residue type r in group g.
_MEMBERSHIP = np.array([[aa in members for aa in PROPERTIES.index] for members in GROUPS.values()])


def _layout():
    names, keep = [], []
    for index in INDICES:
        for operator in OPERATORS:
            for group in GROUPS:
                for aggregation in AGGREGATIONS:
                    kept = not (operator == "ES" and group == "PRT" and aggregation == "Ar")
                    keep.append(kept)
                    if kept:
                        names.append(f"{index}_{operator}_{group}_{aggregation}")
    return names, np.array(keep)


DESCRIPTOR_NAMES, _KEEP = _layout()
ES_MASK = np.array(["_ES_" in name for name in DESCRIPTOR_NAMES])
FRACTION_NAMES = [f"FRAC_{group}" for group in GROUPS]
# Shift and scale per column of the (raw | E-state) value matrix, taken from the
# property table. A group whose SD is below _CONSTANT_RTOL x the column's scale
# counts as constant: the rounding residue of equal values would otherwise turn
# into an arbitrary skewness. The smallest real spread (one differing residue
# among a few hundred) is ~1e-3 of the scale, far above the threshold.
_SHIFT = np.tile(_VALUES.mean(axis=0), len(OPERATORS))
_SCALE = np.tile(_VALUES.std(axis=0), len(OPERATORS))
_CONSTANT_RTOL = 1e-6


def residue_rows(sequence: str) -> np.ndarray:
    """Row of each residue in the property table. `sequence` must already be
    cleaned (`embeddings.clean_sequence`): the table holds the 20 standard
    residues only."""
    return np.fromiter((_ROW_OF[aa] for aa in sequence), dtype=np.intp, count=len(sequence))


@lru_cache(maxsize=16)
def _kernel(offset: int, n: int) -> np.ndarray:
    # 1 / (|i - j| + offset)^2 with a zero diagonal. Toeplitz, so the top-left
    # n x n block serves every shorter sequence; callers slice it.
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)
    with np.errstate(divide="ignore"):
        kernel = 1.0 / (distance + offset) ** 2
    np.fill_diagonal(kernel, 0.0)
    return kernel


def e_state(values: np.ndarray, offset: int) -> np.ndarray:
    """E-state operator along the residue axis, per index column:
    `ES_i = L_i + sum_{j != i} (L_i - L_j) / (|i - j| + offset)^2`."""
    n = len(values)
    size = 1 << max(n - 1, 0).bit_length()  # powers of two: few distinct cached kernels
    kernel = _kernel(offset, max(size, 64))[:n, :n]
    return values + kernel.sum(axis=1)[:, None] * values - kernel @ values


def _aggregate(values: np.ndarray, masks: np.ndarray, counts: np.ndarray):
    """Ar, DE, S of `values` (n, p) over each group mask (g, n) -> 3 x (g, p).

    Power sums by matrix product (a broadcast (g, n, p) deviation array was 2/3
    of the runtime). Values are shifted by the property table's column means
    first, so the central moments recovered from the power sums lose nothing
    measurable to cancellation in float64.
    """
    shifted = values - _SHIFT
    m = masks.astype(float)
    s1, s2, s3 = m @ shifted, m @ shifted ** 2, m @ shifted ** 3
    c = counts[:, None].astype(float)
    mu = np.divide(s1, c, out=np.zeros_like(s1), where=c > 0)
    mean = np.where(c > 0, mu + _SHIFT, 0.0)
    x2 = np.maximum(s2 - c * mu ** 2, 0.0)          # sum (x - mean)^2
    x3 = s3 - 3 * mu * s2 + 2 * c * mu ** 3        # sum (x - mean)^3
    sd = np.sqrt(np.divide(x2, c - 1, out=np.zeros_like(x2), where=c >= 2))
    spread = sd > _CONSTANT_RTOL * _SCALE
    sd = np.where(spread, sd, 0.0)
    skew_ok = (c >= 3) & spread
    denominator = np.where(skew_ok, (c - 1) * (c - 2) * sd ** 3, 1.0)
    skew = np.where(skew_ok, c * x3 / denominator, 0.0)
    return mean, sd, skew


def descriptors(sequence: str, offset: int) -> np.ndarray:
    """All `DESCRIPTOR_NAMES` of one cleaned sequence, float64."""
    rows = residue_rows(sequence)
    raw = _VALUES[rows]
    values = np.concatenate([raw, e_state(raw, offset)], axis=1)  # (n, 2 * n_indices)
    masks = _MEMBERSHIP[:, rows]
    counts = masks.sum(axis=1)
    stats = np.stack(_aggregate(values, masks, counts), axis=-1)  # (group, operator*index, agg)
    stats = stats.reshape(len(GROUPS), len(OPERATORS), len(INDICES), len(AGGREGATIONS))
    return stats.transpose(2, 1, 0, 3).reshape(-1)[_KEEP]


def group_fractions(sequence: str) -> np.ndarray:
    """Share of the sequence's residues in each group, in `GROUPS` order."""
    return _MEMBERSHIP[:, residue_rows(sequence)].mean(axis=1)

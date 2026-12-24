#!/usr/bin/env python3
"""
Metadata table for one (database, test variant), plus its `observed` fit.

Builds one row per canonical test DDI (domain_a <= domain_b, Pfam) from the
split's `<split>_instances.csv` and the run-wide metadata directory:

- domain_metadata.csv (instance_id, pfam_id, uniprot_id, numeric columns):
  averaged per Pfam domain over the split's instances, then emitted per DDI as
  `<col>_min` / `<col>_max` over its two domains -- symmetric, because which
  domain is `a` is arbitrary.
- ddi_metadata.csv (pfam_id_a/b, uniprot_id_a/b, instance_id_a/b, source,
  numeric af_* columns): the rows whose instance pair belongs to this split,
  averaged per DDI. Every numeric column is kept.

On a split domainsplit's coverage guard left without structures
(`masked_all`, --structure_masked) the af_* columns of ddi_metadata.csv are
left out and recorded as dropped: that split carries no structure feature.

Missing values stay missing (no imputation); eval_enrichment counts the rows
they cost. The `observed` target (true label) is fit here once on every
complete test DDI, as the reference row of the report; eval_enrichment.py
refits it per model on that model's rows. Slopes are per SD of this table.
"""

import argparse
import collections
import json
import os

import numpy as np
import pandas as pd

from eval_enrichment import analyse, complete_cases, feature_columns, table_sd
from load_data import canonical_pair

DOMAIN_ID_COLS = {"instance_id", "pfam_id", "uniprot_id"}
DDI_ID_COLS = {
    "pfam_id_a", "pfam_id_b", "uniprot_id_a", "uniprot_id_b",
    "instance_id_a", "instance_id_b", "source",
}


STRUCTURE_MASKED = "no structure in this split (coverage guard: masked_all)"


def without_ddi_metadata(ddi_md):
    """ddi_metadata.csv with no rows, plus {column: reason} for its feature columns.

    For a split the coverage guard masked: build_table then adds no DDI-level
    column, and the report lists each one as dropped instead.
    """
    # By header, not dtype: a header-only file reads every column as object.
    cols = sorted(c for c in ddi_md.columns if c not in DDI_ID_COLS)
    return ddi_md.iloc[0:0], {c: STRUCTURE_MASKED for c in cols}


def _canonical(df, a, b):
    pairs = [canonical_pair(x, y) for x, y in zip(df[a], df[b])]
    df = df.copy()
    df["domain_a"] = [x for x, _ in pairs]
    df["domain_b"] = [y for _, y in pairs]
    return df


def _numeric_columns(df, id_cols, name):
    missing = {c for c in id_cols if c.startswith(("pfam_id", "instance_id"))} - set(df.columns)
    if missing:
        raise SystemExit(f"[metadata] {name} lacks column(s) {sorted(missing)}")
    cols = sorted(c for c in df.columns if c not in id_cols)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) < len(cols):
        print(f"[metadata] {name}: ignoring non-numeric column(s) {sorted(set(cols) - set(numeric))}")
    return numeric


def _check_domain_families(dom, inst):
    """Each selected instance is filed under the family the split gives it.

    The DDI level already validates its pfam columns; the domain level grouped
    by the family `domain_metadata.csv` supplies, so a row filed under the
    wrong family was averaged into that family's means with every column
    populated.
    """
    instance_domain = dict(zip(inst["instance_1"], inst["domain_1"]))
    instance_domain.update(zip(inst["instance_2"], inst["domain_2"]))
    mismatched = [(i, p, instance_domain[i]) for i, p in zip(dom["instance_id"], dom["pfam_id"])
                  if p != instance_domain[i]]
    if mismatched:
        raise SystemExit(f"[metadata] domain_metadata.csv: {len(mismatched)} row(s) whose pfam_id is not "
                         f"the family the split gives that instance (instance_id, pfam_id, split pfam_id), "
                         f"e.g. {mismatched[:5]}")


def _check_one_row_per_pair(ddi):
    """One row per unordered instance pair, over the whole file.

    A pair listed twice, for example once in each orientation, is weighted
    twice in the mean, while the coverage count, which is over unordered
    pairs, still calls the DDI complete. The whole file is checked, not only
    the rows of this split: a duplicate anywhere means the export is wrong,
    and the same file is read again for every other split (ADR 0008).
    """
    pair_keys = [tuple(sorted(p)) for p in zip(ddi["instance_id_a"], ddi["instance_id_b"])]
    counts = collections.Counter(pair_keys)
    repeated = sorted(p for p, n in counts.items() if n > 1)
    if repeated:
        raise SystemExit(f"[metadata] ddi_metadata.csv: {len(repeated)} instance pair(s) appear in more "
                         f"than one row, so their values would be weighted more than once, "
                         f"e.g. {repeated[:5]}")


def build_table(domain_md, ddi_md, instances):
    """One row per canonical DDI: domain_a, domain_b, label, sorted features."""
    if instances.empty:
        raise SystemExit("[metadata] The split has no instance pairs.")
    inst = _canonical(instances, "domain_1", "domain_2")
    inst["label"] = inst["interaction"].astype(int)
    labels = inst.groupby(["domain_a", "domain_b"])["label"].agg(["min", "max"])
    if (labels["min"] != labels["max"]).any():
        raise SystemExit("[metadata] A DDI carries both labels across its instance pairs.")
    table = labels["min"].rename("label").reset_index()

    # Domain level: mean per Pfam domain over this split's instances, then
    # min / max over the DDI's two domains (NaN if either is unknown).
    split_instances = set(inst["instance_1"]) | set(inst["instance_2"])
    dom = domain_md[domain_md["instance_id"].isin(split_instances)]
    _check_domain_families(dom, inst)
    dom_cols = _numeric_columns(domain_md, DOMAIN_ID_COLS, "domain_metadata.csv")
    per_domain = dom.groupby("pfam_id")[dom_cols].mean()
    a = per_domain.reindex(table["domain_a"]).to_numpy(dtype=float)
    b = per_domain.reindex(table["domain_b"]).to_numpy(dtype=float)
    for i, c in enumerate(dom_cols):
        table[f"{c}_min"] = np.minimum(a[:, i], b[:, i])
        table[f"{c}_max"] = np.maximum(a[:, i], b[:, i])

    # DDI level: the metadata rows of this split's instance pairs, either orientation.
    if len(ddi_md):
        _check_one_row_per_pair(ddi_md)
        ddi_cols = _numeric_columns(ddi_md, DDI_ID_COLS, "ddi_metadata.csv")
        clash = set(ddi_cols) & set(table.columns)
        if clash:
            raise SystemExit(f"[metadata] DDI-level column(s) {sorted(clash)} clash with domain-level ones.")
        members = {tuple(sorted(p)) for p in zip(inst["instance_1"], inst["instance_2"])}
        keep = [tuple(sorted(p)) in members for p in zip(ddi_md["instance_id_a"], ddi_md["instance_id_b"])]
        ddi = _canonical(ddi_md[keep], "pfam_id_a", "pfam_id_b")
        # The instance pair is the join key; its Pfam columns must agree with it.
        pair_domains = {tuple(sorted(p)): (a, b) for p, a, b in
                        zip(zip(inst["instance_1"], inst["instance_2"]), inst["domain_a"], inst["domain_b"])}
        wrong = [(ia, ib, a, b) for ia, ib, a, b in zip(ddi["instance_id_a"], ddi["instance_id_b"],
                                                       ddi["domain_a"], ddi["domain_b"])
                 if pair_domains[tuple(sorted((ia, ib)))] != (a, b)]
        if wrong:
            raise SystemExit(f"[metadata] ddi_metadata.csv: {len(wrong)} row(s) whose pfam_id_a/b are not "
                             f"their instance pair's domains (instance_a, instance_b, pfam_a, pfam_b), "
                             f"e.g. {wrong[:5]}")
        per_ddi = ddi.groupby(["domain_a", "domain_b"])[ddi_cols].mean().reset_index()
        table = table.merge(per_ddi, on=["domain_a", "domain_b"], how="left")
        # The mean runs over the pairs that have a value (e.g. only the
        # structure-covered ones). Count the DDIs that holds back pairs for, so
        # the report shows it instead of calling them complete.
        expected = inst.assign(pair=[tuple(sorted(p)) for p in zip(inst["instance_1"], inst["instance_2"])])
        expected = expected.groupby(["domain_a", "domain_b"])["pair"].nunique()
        ddi = ddi.assign(pair=[tuple(sorted(p)) for p in zip(ddi["instance_id_a"], ddi["instance_id_b"])])
        # Each column's mean is taken separately, so coverage is per column: a
        # DDI is partial if any column's value comes from some but not all pairs.
        partial = pd.Series(False, index=expected.index)
        for c in ddi_cols:
            n = ddi[ddi[c].notna()].groupby(["domain_a", "domain_b"])["pair"].nunique()
            n = n.reindex(expected.index).fillna(0)
            partial |= (n > 0) & (n < expected)
        n_partial = int(partial.sum())
    else:
        n_partial = 0

    table = table[["domain_a", "domain_b", "label"] + sorted(table.columns[3:])]
    # A column without a single value means its file's keys missed this split
    # (e.g. another instance-id scheme); every target would skip and the run
    # would "succeed" with an empty section.
    empty = [c for c in table.columns[3:] if table[c].isna().all()]
    if empty:
        raise SystemExit(f"[metadata] {len(empty)} column(s) have no value for any DDI of this split "
                         f"(key mismatch? <col>_min/_max come from domain_metadata.csv, the rest from "
                         f"ddi_metadata.csv): {empty}")
    return table, n_partial


def observed_result(table, threads=1, n_partial_pair_metadata=0, masked_columns=None):
    complete, used, dropped, counts = complete_cases(table, feature_columns(table))
    return {
        "counts": {"n_ddis": int(len(table)), **counts,
                   "n_ddis_partial_pair_metadata": n_partial_pair_metadata},
        "dropped_columns": {**(masked_columns or {}), **dropped},
        "targets": {"observed": analyse("observed", complete[used], complete["label"].to_numpy(),
                                         table_sd(table), threads)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--metadata", required=True, help="Directory with domain_metadata.csv and ddi_metadata.csv")
    p.add_argument("--instances", required=True, help="<split>_instances.csv from DDI_EXTRACTION")
    p.add_argument("--out_table", required=True)
    p.add_argument("--out_observed", required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--structure_masked", action="store_true",
                   help="The coverage guard left this split without structures: leave out ddi_metadata.csv's columns")
    args = p.parse_args()

    read = lambda name: pd.read_csv(os.path.join(args.metadata, name))  # noqa: E731
    instances = pd.read_csv(args.instances, dtype={c: str for c in ("domain_1", "domain_2", "instance_1", "instance_2")})
    ddi_md, masked = read("ddi_metadata.csv"), {}
    if args.structure_masked:
        ddi_md, masked = without_ddi_metadata(ddi_md)
        print(f"[metadata] split without structures (masked_all): leaving out {sorted(masked)}")
    table, n_partial = build_table(read("domain_metadata.csv"), ddi_md, instances)
    table.to_csv(args.out_table, index=False)
    print(f"[metadata] {len(table)} DDIs, {len(table.columns) - 3} feature columns -> {args.out_table}")

    with open(args.out_observed, "w", encoding="utf-8") as fh:
        json.dump(observed_result(table, args.threads, n_partial, masked), fh, indent=1)


if __name__ == "__main__":
    main()

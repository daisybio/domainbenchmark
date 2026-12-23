#! /usr/bin/env python

import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

# STRING's "medium confidence" band, which is also STRING's own default.
DEFAULT_PPI_SCORE_CUTOFF = 400


def canonical_pair(domain_a, domain_b):
    """`(lo, hi)` for a domain pair, so `domain_a` is always the smaller id.

    A DDI is undirected, so the two orientations name the same thing and the
    published `predictions_*.parquet` should not depend on which one a model's
    internal iteration happened to produce. Every writer canonicalises here.

    Plain string comparison is the right order for a Pfam accession: they are
    `PF` plus a zero-padded five-digit number, so lexicographic and numeric order
    coincide (`PF00099` < `PF00100`). It would not hold for a bare integer id --
    another reason the surrogate `domain.id` is not what anything is keyed on.
    """
    a, b = str(domain_a), str(domain_b)
    return (a, b) if a <= b else (b, a)


def load_ppi(path_to_database: Path) -> pd.DataFrame:
    """
    Load the protein-protein interactions of one split database.

    Returns a DataFrame with `protein_1`, `protein_2` and a numeric `score`,
    one row per stored interaction; nothing is written to disk. A row whose
    protein id does not resolve, or whose score is not a finite number, raises
    instead of being dropped (see the two checks below).

    `score` comes back as a **numeric** column or not at all. It was not always
    numeric in the database: domainsplit used to declare
    `protein_protein_interaction.score` with no type (`score,` in
    INIT_DOMAINSPLIT_DB), giving the column BLOB affinity so SQLite stored
    whatever class it was handed -- and INSERT_PPI handed it `parts[2]`, the raw
    string it split out of STRING's links file. pandas then read an `object`
    column and the confidence filter died on
    `'>=' not supported between instances of 'str' and 'int'`.

    domainsplit types the column REAL and parses the score now, so a fresh
    database needs nothing from this function. It stays because a database
    already on disk does not get retyped, and because the check belongs
    somewhere every reader of this column shares: they all compare it to
    `params.ppi_score_cutoff`.
    """
    with sqlite3.connect(path_to_database) as conn:
        ppi_df = pd.read_sql(
            """
            SELECT p1.uniprot_id AS protein_1, p2.uniprot_id AS protein_2,
                   score, protein_id_a, protein_id_b
            FROM protein_protein_interaction
            LEFT JOIN protein AS p1 ON protein_protein_interaction.protein_id_a = p1.id
            LEFT JOIN protein AS p2 ON protein_protein_interaction.protein_id_b = p2.id;
        """,
            conn,
        )

    # The join is a left join so that an edge whose endpoint is missing from
    # `protein` is seen here instead of disappearing from the result set: an
    # inner join would report a smaller interactome and no reason for it.
    unresolved = ppi_df["protein_1"].isna() | ppi_df["protein_2"].isna()
    if unresolved.any():
        # str(), not int(): the id may be NULL (which pandas reads as NaN), or
        # any class the typeless column accepted, and the message has to name
        # it either way.
        missing = sorted({"NULL" if pd.isna(i) else str(i)
                          for side, column in (("protein_1", "protein_id_a"),
                                               ("protein_2", "protein_id_b"))
                          for i in ppi_df.loc[ppi_df[side].isna(), column]})
        raise ValueError(
            f"{path_to_database}: {int(unresolved.sum())} of {len(ppi_df)} "
            "protein_protein_interaction rows name a protein_id that is not in the "
            f"protein table (ids: {missing[:5]}), so the interactome is incomplete."
        )
    ppi_df = ppi_df.drop(columns=["protein_id_a", "protein_id_b"])

    raw_score = ppi_df["score"]
    score = pd.to_numeric(raw_score, errors="coerce")
    # Any row that does not parse is fatal, not dropped. Such a row cannot pass
    # a confidence cutoff, so tolerating it means silently scoring a smaller
    # interactome than the caller asked for -- and one unparseable score means
    # the column holds something other than a number, which is a property of the
    # whole database, not of that row. A NULL is the same thing: domainsplit's
    # INSERT_PPI has no path that writes one, so it is a corrupt or foreign
    # database rather than a missing measurement.
    # `pd.to_numeric` turns "inf" and "-inf" into floats, so a finiteness test
    # has to follow the coercion: an infinite score passes or fails every cutoff
    # regardless of the confidence the database meant to record.
    invalid = score.isna() | ~np.isfinite(score)
    bad = raw_score[invalid]
    if len(bad):
        rows = [f"{a}-{b}={s}" for a, b, s in zip(ppi_df.loc[invalid, "protein_1"],
                                                  ppi_df.loc[invalid, "protein_2"],
                                                  bad.astype(str))]
        raise ValueError(
            f"{path_to_database}: {len(bad)} of {len(ppi_df)} "
            "protein_protein_interaction rows have a score that is not a finite number "
            f"(rows: {sorted(rows)[:5]}) "
            f"(examples: {sorted(set(bad.astype(str)))[:5]}), so no confidence "
            "cutoff can be applied to this interactome. Check "
            "`SELECT typeof(score), count(*) FROM protein_protein_interaction "
            "GROUP BY 1` -- the column was typeless in older domainsplit "
            "schemas, so it holds whatever class the loader inserted."
        )
    ppi_df["score"] = score
    return ppi_df

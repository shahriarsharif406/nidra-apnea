"""Evaluation splits L1, L2, H1 (EVAL_PROTOCOL §5). Each returns a list of (train_idx, test_idx) arrays of
row positions into the feature table (0..len(df)-1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

Split = tuple[np.ndarray, np.ndarray]


def split_L1_random_minutes(df: pd.DataFrame, n_folds: int, seed: int) -> list[Split]:
    """LEAKY on purpose: sklearn KFold(n_folds, shuffle=True, random_state=seed) over rows (minutes)."""
    from sklearn.model_selection import KFold

    return [(tr, te) for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(len(df)))]


def split_L2_official(df: pd.DataFrame) -> list[Split]:
    """LEAKY (shared subjects): single split, train = records starting a/b/c, test = records starting x.
    Raises ValueError if no x records have labels (then L2 is skipped and logged as a deviation)."""
    ids = df["record_id"].astype(str)
    train = np.flatnonzero(ids.str[0].isin(["a", "b", "c"]).to_numpy())
    test = np.flatnonzero((ids.str[0] == "x").to_numpy())
    if not (df["label"].to_numpy()[test] >= 0).any():
        raise ValueError("no labelled x-records: the official L2 split cannot be run (log as a deviation)")
    return [(train, test)]


def split_H1_grouped(df: pd.DataFrame, group_col: str, n_folds: int, seed: int,
                     apnea_fraction: float = 0.10) -> list[Split]:
    """Subject-independent: StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed) with stratum =
    record has >= 10% apnea minutes (computed per group: any member record). Every row of a group lands in
    the same test fold. Call assert_no_group_overlap before returning."""
    from sklearn.model_selection import StratifiedGroupKFold

    labelled = df["label"] >= 0
    frac = (df["label"].where(labelled) == 1).groupby(df["record_id"]).mean()
    high_record = frac >= apnea_fraction
    stratum_of_group = high_record.groupby(df.groupby("record_id")[group_col].first()).any()  # any member record
    stratum = df[group_col].map(stratum_of_group).astype(int).to_numpy()
    groups = df[group_col].to_numpy()
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = [(tr, te) for tr, te in folds.split(np.zeros(len(df)), stratum, groups)]
    assert_no_group_overlap(df, splits, group_col)
    return splits


def inner_group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[Split]:
    """GroupKFold after a seeded permutation of unique groups (for calibration/threshold, inside training)."""
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(groups)
    unique = np.unique(groups)
    k = min(n_folds, len(unique))
    if k < 2:
        raise ValueError(f"need at least 2 distinct groups for an inner split, got {len(unique)}")
    order = np.random.default_rng(seed).permutation(len(unique))
    rank = dict(zip(unique, order))                      # permuted group labels change GroupKFold's tie-breaking
    ranked = np.array([rank[g] for g in groups])
    return [(tr, te) for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=ranked)]


def assert_no_group_overlap(df: pd.DataFrame, splits: list[Split], group_col: str) -> None:
    """AssertionError naming the offending group if any group appears in both train and test of a fold."""
    g = df[group_col].to_numpy()
    for k, (tr, te) in enumerate(splits):
        shared = set(g[tr]) & set(g[te])
        if shared:
            raise AssertionError(f"group {sorted(shared)[0]!r} appears in both train and test of fold {k}")

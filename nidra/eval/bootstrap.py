"""Cluster bootstrap CIs (EVAL_PROTOCOL §10). Resample clusters (subject groups or records), never minutes."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

StatDict = Callable[[pd.DataFrame], "dict[str, float]"]


def cluster_bootstrap(df: pd.DataFrame, cluster_col: str, stat_fn: Callable[[pd.DataFrame], float],
                      B: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    """Point = stat_fn(df). Each replicate: draw len(clusters) cluster ids with replacement
    (rng = np.random.default_rng(seed)), concatenate their rows (a cluster drawn twice appears twice), compute
    stat_fn. NaN replicates are dropped and counted. Returns {"point", "lo", "hi", "B", "n_nan",
    "n_clusters", "method": "cluster-percentile"}."""
    return _cluster_core(df, df, cluster_col, lambda a, _b: {"_": float(stat_fn(a))}, B, seed, alpha,
                         paired=False)["_"]


def paired_gap_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, cluster_col: str,
                         stat_fn: Callable[[pd.DataFrame], float], B: int, seed: int,
                         alpha: float = 0.05) -> dict[str, Any]:
    """CI for stat(a) - stat(b) with the SAME resampled clusters applied to both frames in each replicate
    (clusters present in both only; report n_clusters used). Same return keys as cluster_bootstrap."""
    return _cluster_core(df_a, df_b, cluster_col, lambda a, b: {"_": float(stat_fn(a)) - float(stat_fn(b))},
                         B, seed, alpha, paired=True)["_"]


def record_bootstrap(values: dict[str, np.ndarray], stat_fn: Callable[..., float], B: int, seed: int,
                     alpha: float = 0.05) -> dict[str, Any]:
    """Bootstrap over records for recording-level stats (AHI MAE, bias, sens/spec at 15, kappa). ``values``
    are aligned per-record arrays (e.g. {"est": ..., "ref": ...}); each replicate resamples indices and calls
    stat_fn(**resampled)."""
    names = list(values)
    arrays = {k: np.asarray(v) for k, v in values.items()}
    n = len(arrays[names[0]])
    rng = np.random.default_rng(seed)
    point = float(stat_fn(**arrays))
    reps = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        reps[b] = stat_fn(**{k: v[idx] for k, v in arrays.items()})
    return _summarise(point, reps, B, n, alpha)


def cluster_bootstrap_multi(df: pd.DataFrame, cluster_col: str, stats_fn: StatDict, B: int, seed: int,
                            alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Like cluster_bootstrap but ``stats_fn(df)`` returns a dict of statistics computed on the SAME resample,
    so many metrics share one bootstrap loop. Returns {name: ci dict}."""
    return _cluster_core(df, df, cluster_col, lambda a, _b: stats_fn(a), B, seed, alpha, paired=False)


def paired_gap_bootstrap_multi(df_a: pd.DataFrame, df_b: pd.DataFrame, cluster_col: str, stats_fn: StatDict,
                               B: int, seed: int, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Paired gap stats_fn(a)[k] - stats_fn(b)[k] for every key k with shared resampled clusters."""
    def gap(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
        sa, sb = stats_fn(a), stats_fn(b)
        return {k: sa[k] - sb[k] for k in sa}
    return _cluster_core(df_a, df_b, cluster_col, gap, B, seed, alpha, paired=True)


def _summarise(point: float, reps: np.ndarray, B: int, n_clusters: int, alpha: float) -> dict[str, Any]:
    """Percentile interval over the non-NaN replicates (NaN count reported)."""
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        lo = hi = float("nan")
    else:
        lo, hi = (float(v) for v in np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    return {"point": float(point), "lo": lo, "hi": hi, "B": int(B), "n_nan": int(B - len(finite)),
            "n_clusters": int(n_clusters), "method": "cluster-percentile"}


def _cluster_core(df_a: pd.DataFrame, df_b: pd.DataFrame, cluster_col: str, fn: Callable[..., Any], B: int,
                  seed: int, alpha: float, paired: bool) -> dict[str, dict[str, Any]]:
    """Shared engine: draw cluster ids with replacement, concatenate their rows, evaluate ``fn``.

    ``fn(a, b)`` returns a dict of floats (a, b are the resampled frames; identical when unpaired).
    When paired, only clusters present in both frames are drawn, and the same draw is applied to both.
    """
    pos_a = {k: np.asarray(v) for k, v in df_a.groupby(cluster_col, sort=True).indices.items()}
    pos_b = pos_a if not paired else {k: np.asarray(v) for k, v in df_b.groupby(cluster_col, sort=True).indices.items()}
    clusters = np.array(sorted(set(pos_a) & set(pos_b)) if paired else sorted(pos_a))
    if len(clusters) == 0:
        raise ValueError("no clusters to bootstrap")
    if paired:
        df_a, df_b = df_a.iloc[np.concatenate([pos_a[c] for c in clusters])], df_b.iloc[np.concatenate([pos_b[c] for c in clusters])]
        pos_a = {k: np.asarray(v) for k, v in df_a.groupby(cluster_col, sort=True).indices.items()}
        pos_b = {k: np.asarray(v) for k, v in df_b.groupby(cluster_col, sort=True).indices.items()}
    else:
        df_b = df_a
    point = fn(df_a, df_b)
    rng = np.random.default_rng(seed)
    reps = {k: np.empty(B) for k in point}
    for b in range(B):
        draw = rng.choice(clusters, size=len(clusters), replace=True)
        ra = df_a.iloc[np.concatenate([pos_a[c] for c in draw])]
        rb = ra if not paired else df_b.iloc[np.concatenate([pos_b[c] for c in draw])]
        out = fn(ra, rb)
        for k in reps:
            reps[k][b] = out[k]
    return {k: _summarise(point[k], reps[k], B, len(clusters), alpha) for k in reps}

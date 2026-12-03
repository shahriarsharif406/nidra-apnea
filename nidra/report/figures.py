"""Matplotlib figures (Agg backend), each saved as PNG (200 dpi) and SVG in results/figures/.
Synthetic-data figures get a diagonal 'SYNTHETIC — NOT RESULTS' watermark (check envelope)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nidra.provenance import read_result  # noqa: E402

INK, MUTED, ACCENT, WARN, GOOD = "#1c2530", "#6b7785", "#1f6fb5", "#d9822b", "#2a8f6a"
PROTOCOL_COLOURS = {"L1": "#c2453b", "L2": "#d9822b", "H1": "#1f6fb5", "H1_record": "#6b7785"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK})


def _save(fig: plt.Figure, envelope: dict[str, Any], out_dir: str | Path, stem: str) -> Path:
    """Watermark synthetic figures, then write PNG (200 dpi) and SVG; returns the PNG path."""
    if envelope.get("data_source") != "physionet":
        fig.text(0.5, 0.5, "SYNTHETIC — NOT RESULTS", rotation=30, ha="center", va="center", fontsize=34,
                 color="#c2453b", alpha=0.22, weight="bold")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out / f"{stem}.png"


def _err(ci: dict[str, Any]) -> tuple[float, float]:
    return max(ci["point"] - ci["lo"], 0.0), max(ci["hi"] - ci["point"], 0.0)


def fig_leakage_gap(leakage_payload: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """Bar/point chart: AUROC and accuracy with 95% CIs for L1, L2, H1, H1_record. File leakage_gap.*"""
    prots = [p for p in ("L1", "L2", "H1", "H1_record") if p in leakage_payload["protocols"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=False)
    for ax, metric, label in zip(axes, ("auroc", "accuracy"), ("AUROC", "Accuracy")):
        for i, p in enumerate(prots):
            ci = leakage_payload["protocols"][p]["metrics"]["exclude"][metric]
            ax.errorbar(i, ci["point"], yerr=[[_err(ci)[0]], [_err(ci)[1]]], fmt="o", color=PROTOCOL_COLOURS[p],
                        capsize=4, markersize=8)
            ax.annotate(f"{ci['point']:.2f}", (i, ci["point"]), textcoords="offset points", xytext=(10, -3), fontsize=9)
        ax.set_xticks(range(len(prots)), [p.replace("_", " ") for p in prots])
        ax.set_ylabel(f"{label} (95% CI)")
        ax.set_xlim(-0.5, len(prots) - 0.5)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Same model, same features: only the test protocol changes (L = leaky, H = subject-independent)", fontsize=10)
    return _save(fig, envelope, out_dir, "leakage_gap")


def fig_night_timeline(oof_record: Any, envelope: dict[str, Any], out_dir: str | Path, record_id: str) -> Path:
    """Probability trace vs expert minute labels (shaded), abstained minutes greyed, threshold line.
    File night_<record_id>.*"""
    d = oof_record.sort_values("minute")
    t = d["minute"].to_numpy() / 60.0
    fig, ax = plt.subplots(figsize=(10, 3))
    lab = d["label"].to_numpy()
    for i in np.flatnonzero(lab == 1):
        ax.axvspan(t[i], t[i] + 1 / 60, color=ACCENT, alpha=0.18, lw=0)
    for i in np.flatnonzero(d["abstain"].to_numpy()):
        ax.axvspan(t[i], t[i] + 1 / 60, color=WARN, alpha=0.35, lw=0)
    ax.plot(t, d["p"], color=INK, lw=0.9)
    ax.axhline(float(d["threshold"].iloc[0]), color=ACCENT, ls="--", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("hours from start")
    ax.set_ylabel("P(apnea minute)")
    ax.set_title(f"{record_id}: model probability (line), expert apnea minutes (blue), abstained (orange)", fontsize=10)
    return _save(fig, envelope, out_dir, f"night_{record_id}")


def _scored(per_record: Any) -> pd.DataFrame:
    df = pd.DataFrame(per_record)
    return df[(df["status"] == "ok") & df["ahi_hat"].notna() & df["ahi_ref"].notna()]


def fig_bland_altman(per_record: Any, ba: dict[str, Any], envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """UCDDB AHI Bland-Altman (mean vs difference, bias and LoA lines, AHI 15 marked). File bland_altman_ucddb.*"""
    df = _scored(per_record)
    mean, diff = (df["ahi_hat"] + df["ahi_ref"]) / 2, df["ahi_hat"] - df["ahi_ref"]
    bias = ba["bias"]["point"] if isinstance(ba["bias"], dict) else ba["bias"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(mean, diff, color=ACCENT, s=30)
    for y, ls in ((bias, "-"), (ba["loa_lo"], "--"), (ba["loa_hi"], "--")):
        if y is not None and np.isfinite(y):
            ax.axhline(y, color=INK, ls=ls, lw=1)
    ax.axvline(15, color=WARN, lw=1, ls=":")
    ax.set_xlabel("mean of estimate and reference AHI (events/h)")
    ax.set_ylabel("estimate − reference (events/h)")
    ax.set_title("UCDDB Bland-Altman (solid = bias, dashed = 95% limits, dotted = AHI 15)", fontsize=9)
    return _save(fig, envelope, out_dir, "bland_altman_ucddb")


def fig_ahi_scatter(per_record: Any, envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """AHI_hat vs AHI_ref with identity line and severity bands 5/15/30. File ahi_scatter_ucddb.*"""
    df = _scored(per_record)
    top = max(60.0, float(max(df["ahi_ref"].max(), df["ahi_hat"].max())) * 1.05) if len(df) else 60.0
    fig, ax = plt.subplots(figsize=(5, 5))
    for edge in (5, 15, 30):
        ax.axvline(edge, color=MUTED, lw=0.7, ls=":")
        ax.axhline(edge, color=MUTED, lw=0.7, ls=":")
    ax.plot([0, top], [0, top], color=INK, lw=1)
    ax.scatter(df["ahi_ref"], df["ahi_hat"], color=ACCENT, s=34)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("reference AHI from sleep-lab scoring (events/h)")
    ax.set_ylabel("Nidra AHI estimate (events/h)")
    ax.set_title("UCDDB: estimate vs reference (dotted = severity cut-offs 5, 15, 30)", fontsize=9)
    return _save(fig, envelope, out_dir, "ahi_scatter_ucddb")


def fig_reliability(bins_by_protocol: dict[str, dict], envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """Reliability diagram H1 vs E1. File reliability.*"""
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for name, colour in zip(bins_by_protocol, (ACCENT, WARN)):
        b = bins_by_protocol[name]
        pts = [(m, fp) for m, fp, c in zip(b["mean_pred"], b["frac_pos"], b["count"]) if m is not None and c > 0]
        if pts:
            ax.plot(*zip(*pts), "o-", color=colour, label=f"{name} (ECE {b.get('ece', float('nan')):.3f})")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed fraction of apnea minutes")
    ax.legend(frameon=False)
    return _save(fig, envelope, out_dir, "reliability")


def fig_severity_confusion(confusion: list[list[int]], envelope: dict[str, Any], out_dir: str | Path) -> Path:
    """4x4 counts heat map with numbers in cells. File severity_confusion_ucddb.*"""
    cm = np.asarray(confusion)
    names = ["normal", "mild", "moderate", "severe"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks(range(4), names, rotation=30)
    ax.set_yticks(range(4), names)
    ax.set_xlabel("Nidra estimate")
    ax.set_ylabel("reference (sleep lab)")
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, envelope, out_dir, "severity_confusion_ucddb")


def make_all_figures(results_dir: str | Path) -> list[Path]:
    """Read results/*.json and OOF files, call every fig_* above, return paths written."""
    res = Path(results_dir)
    out = res / "figures"
    paths: list[Path] = []
    leak = None
    if (res / "leakage.json").exists():
        env, leak = read_result(res / "leakage.json")
        paths.append(fig_leakage_gap(leak, env, out))
        h1_oof = res / "oof_apnea_ecg_H1.csv.gz"
        if h1_oof.exists() and "H1" in leak["protocols"]:
            oof = pd.read_csv(h1_oof)
            oof0 = oof[oof["repeat"] == 0]
            per = pd.DataFrame(leak["protocols"]["H1"]["per_record"]).dropna(subset=["ami_ref"]).sort_values("ami_ref")
            if len(per):  # highest- and lowest-burden held-out nights
                for rid in dict.fromkeys([per["record_id"].iloc[-1], per["record_id"].iloc[0]]):
                    paths.append(fig_night_timeline(oof0[oof0["record_id"] == rid], env, out, rid))
    if (res / "external_ucddb.json").exists():
        env, ext = read_result(res / "external_ucddb.json")
        if "bland_altman" in ext:
            paths.append(fig_bland_altman(ext["per_record"], ext["bland_altman"], env, out))
            paths.append(fig_ahi_scatter(ext["per_record"], env, out))
            paths.append(fig_severity_confusion(ext["severity"]["confusion"], env, out))
        if leak is not None and "H1" in leak["protocols"]:
            bins = {"H1": leak["protocols"]["H1"]["reliability"], "E1": ext["minute_metrics"]["reliability"]}
            paths.append(fig_reliability(bins, env, out))
    return paths

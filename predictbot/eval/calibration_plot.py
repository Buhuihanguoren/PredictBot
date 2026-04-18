"""
Generate calibration reliability diagram from LOOCV results.

Usage:
    python -m predictbot.eval.calibration_plot
    python -m predictbot.eval.calibration_plot --out docs/calibration.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"

# LOOCV week files — auto-discovered via glob so adding a new week just drops
# in a new `results/forecastbench_all_ctx*.json` without code edits.
# Prospective (unresolved) runs are excluded by filename; any remaining rows
# without resolutions are filtered in load_rows().
def _discover_loocv_files() -> list[str]:
    matches = sorted(RESULTS_DIR.glob("forecastbench_all_ctx*.json"))
    return [p.name for p in matches if "prospective" not in p.name]


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _brier(p_yes: list[float], resolved: list[float]) -> float:
    return float(np.mean((np.array(p_yes) - np.array(resolved)) ** 2))


def _ece(p_yes: list[float], resolved: list[float], n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    p = np.array(p_yes)
    r = np.array(resolved)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins, bins[1:]):
        mask = (p >= lo) & (p < hi)
        if mask.sum():
            ece += mask.sum() * abs(p[mask].mean() - r[mask].mean())
    return ece / len(p)


def load_rows() -> list[dict]:
    rows = []
    files = _discover_loocv_files()
    if not files:
        print(f"  [warn] no LOOCV files found under {RESULTS_DIR}")
        return []
    for fname in files:
        path = RESULTS_DIR / fname
        with open(path) as f:
            data = json.load(f)
        for r in data.get("rows", []):
            # Drop unresolved rows (prospective pre-registrations, etc.)
            if r.get("resolved_to") is None:
                continue
            if "p_model" not in r:
                continue
            rows.append(r)
    print(f"  [calibration] loaded {len(rows)} rows from {len(files)} files")
    return rows


def calibration_data(
    rows: list[dict], n_bins: int = 10
) -> tuple[list, list, list, list, list]:
    """Return bin_centres, mean_pred, fraction_yes, ci_lo, ci_hi, bin_counts."""
    p_yes = np.array([r["p_model"] for r in rows])
    resolved = np.array([float(r["resolved_to"]) for r in rows])

    bins = np.linspace(0, 1, n_bins + 1)
    centres, mean_pred, frac_yes, ci_lo, ci_hi, counts = [], [], [], [], [], []

    for lo, hi in zip(bins, bins[1:]):
        mask = (p_yes >= lo) & (p_yes < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        c_lo, c_hi = _wilson_ci(int(resolved[mask].sum()), n)
        centres.append((lo + hi) / 2)
        mean_pred.append(float(p_yes[mask].mean()))
        frac_yes.append(float(resolved[mask].mean()))
        ci_lo.append(c_lo)
        ci_hi.append(c_hi)
        counts.append(n)

    return mean_pred, frac_yes, ci_lo, ci_hi, counts


def make_plot(out_path: Path) -> None:
    rows = load_rows()
    if not rows:
        print("No data found. Check RESULTS_DIR.")
        return

    p_yes_all = [r["p_model"] for r in rows]
    resolved_all = [float(r["resolved_to"]) for r in rows]
    n_total = len(rows)
    brier = _brier(p_yes_all, resolved_all)
    ece = _ece(p_yes_all, resolved_all)

    mean_pred, frac_yes, ci_lo, ci_hi, counts = calibration_data(rows)

    # ── layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 8), facecolor="#fafafa")
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    ax_cal = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1], sharex=ax_cal)

    # ── calibration panel ─────────────────────────────────────────────────────
    # Shaded regions: overconfident above diagonal, underconfident below
    ax_cal.fill_between([0, 1], [0, 1], [1, 1],
                        color="#fee0d2", alpha=0.35, label="Overconfident zone")
    ax_cal.fill_between([0, 1], [0, 0], [0, 1],
                        color="#deebf7", alpha=0.35, label="Underconfident zone")

    # Perfect calibration diagonal
    ax_cal.plot([0, 1], [0, 1], color="#636363", lw=1.5, ls="--",
                label="Perfect calibration", zorder=3)

    # Error bars (Wilson 95% CI)
    err_lo = [f - lo for f, lo in zip(frac_yes, ci_lo)]
    err_hi = [hi - f for f, hi in zip(frac_yes, ci_hi)]
    ax_cal.errorbar(
        mean_pred, frac_yes,
        yerr=[err_lo, err_hi],
        fmt="o", color="#2166ac", ecolor="#74add1",
        capsize=4, capthick=1.5, ms=8, lw=1.8,
        label="PredictBot (LOOCV)", zorder=5,
    )

    # Annotate each dot with n= count
    for xp, yp, n in zip(mean_pred, frac_yes, counts):
        ax_cal.annotate(
            f"n={n}",
            xy=(xp, yp), xytext=(0, 10),
            textcoords="offset points",
            fontsize=7, color="#555555",
            ha="center",
        )

    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.08)
    ax_cal.set_ylabel("Actual frequency (YES)", fontsize=12, labelpad=8)
    ax_cal.tick_params(labelbottom=False)
    ax_cal.grid(True, color="#dddddd", lw=0.7)
    ax_cal.set_facecolor("#fafafa")

    # Stats box (top-left)
    # 3 of 4 LOOCV week files store p_model with global priors (α=0.5, prior=0.39),
    # so the Brier computed here (~0.22) is higher than the headline 0.186.
    # The headline uses per-source priors fit via leave-one-week-out CV.
    # Calibration *shape* (dot positions) is valid either way — only the
    # absolute Brier in this box differs from the headline.
    priors_path = ROOT / "predictbot" / "eval" / "priors.json"
    per_src_brier_label = ""
    if priors_path.exists():
        try:
            import json as _json
            _priors = _json.loads(priors_path.read_text(encoding="utf-8"))
            _src_map = _priors.get("priors", {})
            _fb = _priors.get("fallback", {"alpha": 0.5, "prior": 0.39})
            _p_adj, _r_adj = [], []
            for r in rows:
                src = r.get("source", "")
                sp = _src_map.get(src, _fb)
                a, pr = float(sp["alpha"]), float(sp["prior"])
                p_c = max(0.05, min(0.95, r["p_model"]))
                p_c = r.get("p_clamped", p_c)
                p_adj = (1 - a) * p_c + a * pr
                _p_adj.append(p_adj)
                _r_adj.append(float(r["resolved_to"]))
            per_src_brier = float(np.mean((np.array(_p_adj) - np.array(_r_adj)) ** 2))
            per_src_brier_label = f"\nBrier (per-source prior) = {per_src_brier:.4f}  ← headline"
        except Exception:
            pass
    stats_text = (
        f"n = {n_total:,} held-out questions (4 weeks, non-overlapping)\n"
        f"Brier (global prior, α=0.5) = {brier:.4f}  ← this plot's dots"
        f"{per_src_brier_label}\n"
        f"ECE  = {ece:.4f}  (0 = perfectly calibrated)"
    )
    ax_cal.text(
        0.03, 0.97, stats_text,
        transform=ax_cal.transAxes,
        fontsize=9, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#cccccc", alpha=0.9),
    )

    # Legend
    ax_cal.legend(loc="lower right", fontsize=9, framealpha=0.9)

    # Title
    ax_cal.set_title(
        "PredictBot Calibration — Leave-one-week-out validation\n"
        "ForecastBench 2026-02-15 → 2026-03-29",
        fontsize=12, fontweight="bold", pad=10,
    )

    # Beginner annotation — explain the diagonal
    ax_cal.annotate(
        "Dots on this line = perfect calibration.\nIf you say 60%, it happens 60% of the time.",
        xy=(0.50, 0.50), xytext=(0.62, 0.25),
        fontsize=8, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.4", fc="#ffffcc", ec="#aaaaaa", alpha=0.95),
    )
    # Note about shrinkage clustering
    ax_cal.annotate(
        "Shrinkage pulls predictions\ntoward ~39-50% base rate\n(intentional — avoids overconfidence)",
        xy=(0.47, 0.47), xytext=(0.68, 0.68),
        fontsize=7.5, color="#444444",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0f0ff", ec="#aaaacc", alpha=0.90),
    )

    # ── histogram panel ───────────────────────────────────────────────────────
    p_arr = np.array(p_yes_all)
    bins = np.linspace(0, 1, 11)
    hist_counts, _ = np.histogram(p_arr, bins=bins)
    bin_centres = (bins[:-1] + bins[1:]) / 2

    ax_hist.bar(
        bin_centres, hist_counts, width=0.09,
        color="#2166ac", alpha=0.55, edgecolor="white", lw=0.5,
    )
    ax_hist.set_xlabel("Predicted probability (YES)", fontsize=12, labelpad=8)
    ax_hist.set_ylabel("# questions", fontsize=10, labelpad=4)
    ax_hist.set_facecolor("#fafafa")
    ax_hist.grid(True, axis="y", color="#dddddd", lw=0.7)
    ax_hist.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_hist.set_xticklabels(
        ["0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%", "90%", "100%"]
    )

    # ── save ──────────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out_path}  ({n_total} questions, Brier={brier:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate calibration reliability diagram")
    parser.add_argument(
        "--out", default=str(ROOT / "docs" / "calibration.png"),
        help="Output PNG path (default: docs/calibration.png)",
    )
    args = parser.parse_args()
    make_plot(Path(args.out))


if __name__ == "__main__":
    main()

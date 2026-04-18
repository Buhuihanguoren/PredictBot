"""
multi_week_analysis.py — aggregate multi-week forecastbench results.

Reads the saved bench JSONs from multiple historical weeks and:
1. Reports per-week Brier (no priors, global shrinkage, per-source priors)
2. Does leave-one-week-out prior fitting — fit on N-1 weeks, score on held
   out week, rotate. Reports aggregate honest Brier across all 1600+ rows.
3. Per-source breakdown across all weeks combined.
4. Comparison table vs SOTA.
5. Writes a summary markdown.

Usage:
    python -m predictbot.eval.multi_week_analysis \\
        --inputs results/forecastbench_all_ctx_*.json \\
                 results/forecastbench_all_ctx_nopriors_*.json
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from predictbot.eval._common import ROOT, _brier, _log_loss, shrunk
from predictbot.eval.fit_priors import ALPHA_GRID, PRIOR_GRID, best_alpha_prior

RESULTS_DIR = ROOT / "results"


def load_week(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["rows"]
    # Tag each row with the source week (derive from questions_file or timestamp)
    qfile = Path(d.get("questions_file", "")).name
    week = qfile.replace("-llm.json", "") or d.get("timestamp", "")[:10]
    for r in rows:
        r["_week"] = week
        # Ensure p_clamped is available
        if "p_clamped" not in r:
            r["p_clamped"] = r.get("p_model", 0.5)
    return {"path": str(path), "week": week, "rows": rows, "n": len(rows)}


def summarize(rows: list[dict], pred_key: str) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    brier = sum(_brier(r[pred_key], r["resolved_to"]) for r in rows) / n
    ll = sum(_log_loss(r[pred_key], r["resolved_to"]) for r in rows) / n
    return {"n": n, "brier": round(brier, 4), "log_loss": round(ll, 4)}


def per_source(rows: list[dict], pred_key: str) -> dict:
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    return {s: summarize(rs, pred_key) for s, rs in sorted(by_src.items())}


def fit_and_apply(train: list[dict], test: list[dict]) -> list[float]:
    """Fit per-source (alpha, prior) on train, apply to test, return p values."""
    by_src_train = defaultdict(list)
    for r in train:
        by_src_train[r["source"]].append(r)
    source_params: dict[str, tuple[float, float]] = {}
    for s, rs in by_src_train.items():
        a, pr, _ = best_alpha_prior(rs)
        source_params[s] = (a, pr)
    out = []
    for r in test:
        a, pr = source_params.get(r["source"], (0.5, 0.39))
        out.append(shrunk(r["p_clamped"], pr, a))
    return out


def bootstrap_brier_ci(
    preds: list[tuple[float, float]],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap percentile CI on Brier score."""
    import random
    rng = random.Random(seed)
    n = len(preds)
    boot = []
    for _ in range(n_boot):
        sample = rng.choices(preds, k=n)
        boot.append(sum(_brier(p, y) for p, y in sample) / n)
    boot.sort()
    lo_idx = int(n_boot * (1 - ci) / 2)
    hi_idx = int(n_boot * (1 - (1 - ci) / 2)) - 1
    return round(boot[lo_idx], 4), round(boot[hi_idx], 4)


def leave_one_week_out(weeks: list[dict]) -> dict:
    """Fit on N-1 weeks, score held-out week. Rotate. Return aggregate + per-week."""
    per_week: dict[str, dict] = {}
    agg_preds: list[tuple[float, float, str]] = []  # (p, y, source)
    for i, held in enumerate(weeks):
        train = [r for j, w in enumerate(weeks) if j != i for r in w["rows"]]
        test = held["rows"]
        if not train or not test:
            continue
        p_fitted = fit_and_apply(train, test)
        ys = [r["resolved_to"] for r in test]
        brier = sum(_brier(p, y) for p, y in zip(p_fitted, ys)) / len(test)
        ll = sum(_log_loss(p, y) for p, y in zip(p_fitted, ys)) / len(test)
        per_week[held["week"]] = {
            "n_train": len(train),
            "n_test": len(test),
            "brier": round(brier, 4),
            "log_loss": round(ll, 4),
        }
        for p, r in zip(p_fitted, test):
            agg_preds.append((p, r["resolved_to"], r["source"]))

    # Aggregate
    n = len(agg_preds)
    agg_brier = sum(_brier(p, y) for p, y, _ in agg_preds) / n if n else 0.0
    agg_ll = sum(_log_loss(p, y) for p, y, _ in agg_preds) / n if n else 0.0
    ci_lo, ci_hi = bootstrap_brier_ci([(p, y) for p, y, _ in agg_preds])
    # Per source across all weeks
    by_src = defaultdict(list)
    for p, y, s in agg_preds:
        by_src[s].append((p, y))
    per_src_agg = {}
    for s, preds in sorted(by_src.items()):
        ns = len(preds)
        bs = sum(_brier(p, y) for p, y in preds) / ns
        per_src_agg[s] = {"n": ns, "brier": round(bs, 4)}
    return {
        "per_week": per_week,
        "aggregate": {
            "n": n,
            "brier": round(agg_brier, 4),
            "log_loss": round(agg_ll, 4),
            "brier_95ci": (ci_lo, ci_hi),
        },
        "per_source_aggregate": per_src_agg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs",
        nargs="+",
        help="Glob(s) of forecastbench_*.json files (retrospective, not prospective)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / f"multi_week_analysis_{datetime.now().strftime('%Y-%m-%d_%H%M')}.md",
    )
    args = ap.parse_args()

    paths: list[Path] = []
    if args.inputs:
        for pat in args.inputs:
            paths.extend(Path(p) for p in glob.glob(pat))
    else:
        # Default: pick up all retrospective all-source runs
        paths = [Path(p) for p in glob.glob(str(RESULTS_DIR / "forecastbench_all_ctx*.json"))]
        paths = [p for p in paths if "prospective" not in p.name]

    if not paths:
        print("No input files found. Pass --inputs <glob>.")
        return

    # Dedupe by week (keep latest)
    weeks_by_name: dict[str, dict] = {}
    for p in sorted(paths):
        w = load_week(p)
        weeks_by_name[w["week"]] = w  # latest wins
    weeks = sorted(weeks_by_name.values(), key=lambda w: w["week"])

    print(f"Loaded {len(weeks)} weeks:")
    for w in weeks:
        print(f"  {w['week']}  n={w['n']}  ({Path(w['path']).name})")

    all_rows = [r for w in weeks for r in w["rows"]]
    n_total = len(all_rows)
    print(f"\nTotal rows across weeks: {n_total}")

    # 1. Baselines
    ys_all = [r["resolved_to"] for r in all_rows]
    base_rate = sum(ys_all) / n_total
    bl_05 = sum(_brier(0.5, y) for y in ys_all) / n_total
    bl_br = sum(_brier(base_rate, y) for y in ys_all) / n_total
    print(f"Base rate: {base_rate:.4f}")
    print(f"always_0.5       Brier = {bl_05:.4f}")
    print(f"always_base_rate Brier = {bl_br:.4f}")

    # 2. Model with fixed shrinkage (global alpha=0.5, prior=0.39)
    p_global = [shrunk(r["p_clamped"], 0.39, 0.5) for r in all_rows]
    brier_global = sum(_brier(p, y) for p, y in zip(p_global, ys_all)) / n_total
    print(f"\nFixed (alpha=0.5, prior=0.39)  Brier = {brier_global:.4f}")

    # 3. Leave-one-week-out per-source priors
    print("\n=== Leave-one-week-out per-source prior fitting ===")
    loo = leave_one_week_out(weeks)
    ci = loo['aggregate']['brier_95ci']
    print(f"Aggregate (honest, n={loo['aggregate']['n']}):  "
          f"Brier = {loo['aggregate']['brier']}  "
          f"95% CI [{ci[0]}, {ci[1]}]  "
          f"LL = {loo['aggregate']['log_loss']}")
    print()
    print(f"{'week':12s}  n_test  n_train  brier   log_loss")
    for week, r in sorted(loo["per_week"].items()):
        print(f"{week:12s}  {r['n_test']:5d}  {r['n_train']:6d}  "
              f"{r['brier']:.4f}  {r['log_loss']:.4f}")

    print()
    print("Per source (aggregate across all weeks, honest priors):")
    for s, r in sorted(loo["per_source_aggregate"].items()):
        print(f"  {s:10s}  n={r['n']:4d}  brier={r['brier']:.4f}")

    # 4. SOTA comparison
    sota = {
        "Human crowd": 0.149,
        "GPT-4 + retrieval (Halawi 2024)": 0.179,
        "Gemini-2.5-Flash (BrierBench)": 0.181,
        "PredictBot (multi-week honest)": loo["aggregate"]["brier"],
        "PredictBot (fixed shrinkage)": round(brier_global, 4),
        "always_base_rate": round(bl_br, 4),
        "always_0.5": round(bl_05, 4),
    }
    print("\n=== SOTA comparison ===")
    for k, v in sorted(sota.items(), key=lambda x: x[1]):
        print(f"  {k:40s}  {v:.4f}")

    # 5. Write markdown
    md = [
        f"# Multi-week ForecastBench analysis",
        f"",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"Weeks: {len(weeks)}  ({', '.join(w['week'] for w in weeks)})",
        f"Total rows: {n_total}",
        f"Base rate: {base_rate:.4f}",
        f"",
        f"## Headline",
        f"",
        f"| System | Brier | Notes |",
        f"|---|---|---|",
    ]
    ci = loo['aggregate']['brier_95ci']
    for k, v in sorted(sota.items(), key=lambda x: x[1]):
        ci_note = f" 95% CI [{ci[0]}, {ci[1]}]" if k == "PredictBot (multi-week honest)" else ""
        md.append(f"| {k} | {v:.4f} |{ci_note} |")
    md.extend([
        f"",
        f"## Per-week leave-one-out Brier",
        f"",
        f"| Week | n_test | n_train | Brier | Log-loss |",
        f"|---|---|---|---|---|",
    ])
    for week, r in sorted(loo["per_week"].items()):
        md.append(f"| {week} | {r['n_test']} | {r['n_train']} | {r['brier']} | {r['log_loss']} |")
    md.extend([
        f"",
        f"## Per-source (aggregate, honest priors)",
        f"",
        f"| Source | n | Brier |",
        f"|---|---|---|",
    ])
    for s, r in sorted(loo["per_source_aggregate"].items()):
        md.append(f"| {s} | {r['n']} | {r['brier']} |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()

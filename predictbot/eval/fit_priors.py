"""
fit_priors.py — per-source shrinkage priors, fit + score via k-fold CV.

Background: the global prior (0.39) hurts us on sources with extreme skew
(acled 8% YES, dbnomics 90% YES). Replacing the fixed prior with a
per-source learned prior should cut overall Brier by ~0.02-0.05.

Method:
1. Load one or more saved forecastbench bench jsons (must have p_clamped +
   resolved_to + source for every row). Multiple files are concatenated so
   priors are fit on the full dataset instead of a single week.
2. For each source, run k-fold CV (k=5 if n >= 10, else LOO). On each train
   split, sweep (alpha, prior) on a small grid and pick the (alpha, prior)
   with lowest train Brier. Score on the held-out test split.
3. Aggregate held-out predictions and report overall Brier vs:
   - original (global prior, global alpha) saved in the json
   - per-source best (fit on ALL rows in-sample — optimistic upper bound)
   - per-source honest (k-fold held-out — real number)
4. Fit a final (alpha, prior) per source on ALL rows of each source. Save
   as a priors table for use by the live predictor.

Usage (single file, backwards-compatible):
    python -m predictbot.eval.fit_priors \\
        --input results/forecastbench_all_ctx_2026-04-14_2301.json

Usage (multiple files — recommended, fits on full dataset):
    python -m predictbot.eval.fit_priors \\
        --inputs results/forecastbench_all_ctx_2026-04-14_2301.json \\
                 results/forecastbench_all_ctx_nopriors_2026-04-15_0411.json \\
                 results/forecastbench_all_ctx_nopriors_2026-04-15_1139.json \\
                 results/forecastbench_all_ctx_nopriors_2026-04-15_1208.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from predictbot.eval._common import ROOT, shrunk

ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PRIOR_GRID = tuple(round(x, 2) for x in [i / 20 for i in range(1, 20)])  # 0.05..0.95


def brier(preds: list[tuple[float, float]]) -> float:
    return sum((p - y) ** 2 for p, y in preds) / len(preds)


def best_alpha_prior(train: list[dict]) -> tuple[float, float, float]:
    """Return (best_alpha, best_prior, train_brier) by grid search."""
    best = (0.5, 0.39, float("inf"))
    for a in ALPHA_GRID:
        for pr in PRIOR_GRID:
            b = brier([(shrunk(r["p_clamped"], pr, a), r["resolved_to"]) for r in train])
            if b < best[2]:
                best = (a, pr, b)
    return best


def kfold_eval(rows: list[dict], k: int = 5, seed: int = 42) -> list[tuple[float, float]]:
    """Return held-out (p, y) pairs using k-fold CV per source.

    If n < k, falls back to leave-one-out.
    """
    n = len(rows)
    if n < 2:
        # Single row — just use global-ish defaults, no CV possible
        return [(shrunk(rows[0]["p_clamped"], 0.39, 0.5), rows[0]["resolved_to"])]
    if n < k:
        k = n  # LOO
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    out: list[tuple[float, float]] = []
    for i in range(k):
        test_idx = set(folds[i])
        train = [rows[j] for j in range(n) if j not in test_idx]
        test = [rows[j] for j in folds[i]]
        a, pr, _ = best_alpha_prior(train)
        for r in test:
            out.append((shrunk(r["p_clamped"], pr, a), r["resolved_to"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    # --inputs (nargs+) is preferred; --input kept for backwards compatibility
    ap.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=None,
        help="One or more bench JSON files to concatenate before fitting.",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "forecastbench_all_ctx_2026-04-14_2301.json",
        help="Single bench JSON (backwards-compatible; ignored if --inputs given).",
    )
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "predictbot" / "eval" / "priors.json",
    )
    args = ap.parse_args()

    input_paths = args.inputs if args.inputs else [args.input]

    rows: list[dict] = []
    for path in input_paths:
        d = json.loads(path.read_text(encoding="utf-8"))
        week_rows = d["rows"]
        rows.extend(week_rows)
        print(f"  {len(week_rows):4d} rows  ← {path.name}")

    print(f"Total: {len(rows)} rows from {len(input_paths)} file(s)")

    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)

    print(f"Loaded {len(rows)} rows total")
    print(f"Sources: {dict((s, len(rs)) for s, rs in sorted(by_src.items()))}")
    print()

    # Original (what the bench reported)
    orig_brier = brier([(r["p_model"], r["resolved_to"]) for r in rows])
    print(f"Original (fixed prior=0.39, alpha=0.50):  Brier = {orig_brier:.4f}")

    # In-sample optimistic per-source
    in_sample_preds: list[tuple[float, float]] = []
    for s, rs in sorted(by_src.items()):
        a, pr, _ = best_alpha_prior(rs)
        for r in rs:
            in_sample_preds.append(
                (shrunk(r["p_clamped"], pr, a), r["resolved_to"])
            )
    opt_brier = brier(in_sample_preds)
    print(f"Per-source in-sample (optimistic):        Brier = {opt_brier:.4f}")

    # Honest k-fold CV per source
    honest_preds: list[tuple[float, float]] = []
    per_src_honest: dict[str, float] = {}
    for s, rs in sorted(by_src.items()):
        src_preds = kfold_eval(rs, k=args.k)
        honest_preds.extend(src_preds)
        per_src_honest[s] = brier(src_preds)
    honest_brier = brier(honest_preds)
    print(f"Per-source honest k-fold (k={args.k}):             Brier = {honest_brier:.4f}")
    print()

    # Per-source breakdown: original Brier vs honest per-source Brier
    print(f"{'source':10s}  n    orig    honest   delta")
    for s, rs in sorted(by_src.items()):
        n = len(rs)
        orig_s = brier([(r["p_model"], r["resolved_to"]) for r in rs])
        new_s = per_src_honest[s]
        print(f"{s:10s}  {n:3d}  {orig_s:.4f}  {new_s:.4f}  {orig_s - new_s:+.4f}")

    # Final fit: use ALL rows of each source to pick (alpha, prior) saved to disk
    print()
    print("Fitting final (alpha, prior) per source on ALL rows of that source...")
    priors: dict[str, dict] = {}
    for s, rs in sorted(by_src.items()):
        a, pr, tb = best_alpha_prior(rs)
        ys = [r["resolved_to"] for r in rs]
        priors[s] = {
            "alpha": a,
            "prior": pr,
            "n": len(rs),
            "yes_rate": round(sum(ys) / len(ys), 4),
            "train_brier": round(tb, 4),
        }
        print(f"  {s:10s}  alpha={a:.1f}  prior={pr:.2f}  n={len(rs):3d}  "
              f"yes={priors[s]['yes_rate']:.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "source_json": [str(p) for p in input_paths],
                "k_fold": args.k,
                "alpha_grid": list(ALPHA_GRID),
                "prior_grid": list(PRIOR_GRID),
                "original_brier": round(orig_brier, 4),
                "optimistic_brier": round(opt_brier, 4),
                "honest_kfold_brier": round(honest_brier, 4),
                "fallback": {"alpha": 0.5, "prior": 0.39},
                "priors": priors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(f"Saved: {args.out}")
    print()
    print("=" * 60)
    print(f"  ORIGINAL            Brier = {orig_brier:.4f}")
    print(f"  PER-SOURCE (honest) Brier = {honest_brier:.4f}")
    print(f"  improvement                 {orig_brier - honest_brier:+.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()

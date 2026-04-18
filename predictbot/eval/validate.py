"""
validate.py — Bootstrap CI + k-fold CV on existing bench JSON.

No GPU needed. Reads all_predictions from the JSON, resamples/splits,
reports whether the best combo's edge over baselines is statistically real.

Usage:
    python -m predictbot.eval.validate results/bench_curated_2026-04-11_1333.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from predictbot.eval._common import CURATED_BASE_RATE, _brier, _log_loss, shrunk


def _mean_brier(preds: list[dict], alpha: float, base_rate: float) -> float:
    n = len(preds)
    return sum(_brier(shrunk(float(p["p"]), base_rate, alpha), int(p["y"])) for p in preds) / n


def bootstrap_ci(
    preds: list[dict],
    alpha: float,
    base_rate: float,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap CI on Brier score and delta vs baselines."""
    rng = random.Random(seed)
    n = len(preds)

    bl_05 = sum(_brier(0.5, int(p["y"])) for p in preds) / n
    bl_br = sum(_brier(base_rate, int(p["y"])) for p in preds) / n
    obs_brier = _mean_brier(preds, alpha, base_rate)

    briers = []
    deltas_05 = []
    deltas_br = []
    for _ in range(n_boot):
        sample = rng.choices(preds, k=n)
        b = _mean_brier(sample, alpha, base_rate)
        b_05 = sum(_brier(0.5, int(p["y"])) for p in sample) / n
        b_br = sum(_brier(base_rate, int(p["y"])) for p in sample) / n
        briers.append(b)
        deltas_05.append(b_05 - b)  # positive = model wins
        deltas_br.append(b_br - b)

    briers.sort()
    deltas_05.sort()
    deltas_br.sort()
    lo = (1 - ci) / 2
    hi = 1 - lo
    idx_lo = int(n_boot * lo)
    idx_hi = int(n_boot * hi) - 1

    return {
        "obs_brier": round(obs_brier, 5),
        "bl_05": round(bl_05, 5),
        "bl_br": round(bl_br, 5),
        "brier_ci": (round(briers[idx_lo], 5), round(briers[idx_hi], 5)),
        "delta_vs_05_ci": (round(deltas_05[idx_lo], 5), round(deltas_05[idx_hi], 5)),
        "delta_vs_br_ci": (round(deltas_br[idx_lo], 5), round(deltas_br[idx_hi], 5)),
        "pct_boot_beats_05": round(sum(1 for d in deltas_05 if d > 0) / n_boot, 3),
        "pct_boot_beats_br": round(sum(1 for d in deltas_br if d > 0) / n_boot, 3),
        "n_boot": n_boot,
    }


def kfold_cv(
    preds: list[dict],
    base_rate: float,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    k: int = 5,
    seed: int = 42,
) -> dict:
    """K-fold CV: fit alpha on k-1 folds, score on held-out fold."""
    rng = random.Random(seed)
    indices = list(range(len(preds)))
    rng.shuffle(indices)
    folds = [[] for _ in range(k)]
    for i, idx in enumerate(indices):
        folds[i % k].append(idx)

    fold_results = []
    for fold_i in range(k):
        test_idx = set(folds[fold_i])
        train = [preds[j] for j in range(len(preds)) if j not in test_idx]
        test = [preds[j] for j in folds[fold_i]]

        # fit alpha on train
        best_a, best_b = None, float("inf")
        for a in alphas:
            b = _mean_brier(train, a, base_rate)
            if b < best_b:
                best_a, best_b = a, b

        # score on test
        test_b = _mean_brier(test, best_a, base_rate)
        fold_results.append({"fold": fold_i, "alpha": best_a, "train_brier": round(best_b, 5), "test_brier": round(test_b, 5)})

    mean_test = sum(f["test_brier"] for f in fold_results) / k
    return {
        "k": k,
        "folds": fold_results,
        "mean_test_brier": round(mean_test, 5),
        "alphas_chosen": [f["alpha"] for f in fold_results],
    }


def _iter_evals(bench: dict):
    """Yield (model_name, prompt_label, eval_dict) from nested schema."""
    for r in bench.get("results", []):
        if "evals" not in r:
            continue
        for label, ev in r["evals"].items():
            if ev.get("all_predictions"):
                yield r["name"], label, ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", help="Path to bench JSON")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    bench = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    is_curated = bench.get("dataset_tag") == "curated"
    base_rate = CURATED_BASE_RATE if is_curated else None

    if base_rate is None:
        # compute from data
        for _, _, ev in _iter_evals(bench):
            preds = ev["all_predictions"]
            base_rate = sum(int(p["y"]) for p in preds) / len(preds)
            break

    print(f"Dataset: {bench.get('dataset_tag')}  base_rate={base_rate:.3f}")
    print(f"Bootstrap: {args.n_boot} resamples  |  K-fold: k={args.k}")
    print()

    all_rows = []
    for model, label, ev in _iter_evals(bench):
        preds = ev["all_predictions"]

        # k-fold first (picks best alpha)
        kf = kfold_cv(preds, base_rate, k=args.k)

        # bootstrap with the k-fold's most common alpha
        from collections import Counter
        alpha_counts = Counter(kf["alphas_chosen"])
        best_alpha = alpha_counts.most_common(1)[0][0]

        bs = bootstrap_ci(preds, best_alpha, base_rate, n_boot=args.n_boot)

        all_rows.append({
            "model": model, "prompt": label, "alpha": best_alpha,
            "kf": kf, "bs": bs,
        })

    # sort by bootstrap observed brier
    all_rows.sort(key=lambda r: r["bs"]["obs_brier"])

    # print results
    print("=" * 90)
    print(f"{'Model':<28} {'Prompt':<16} {'α':>4} {'Brier':>8} {'95% CI':>18} "
          f"{'Δ vs BR CI':>18} {'P(beat BR)':>10}")
    print("=" * 90)

    bl_br = all_rows[0]["bs"]["bl_br"] if all_rows else 0

    for r in all_rows:
        bs = r["bs"]
        ci = f"[{bs['brier_ci'][0]:.4f}, {bs['brier_ci'][1]:.4f}]"
        dci = f"[{bs['delta_vs_br_ci'][0]:.4f}, {bs['delta_vs_br_ci'][1]:.4f}]"
        print(f"{r['model']:<28} {r['prompt']:<16} {r['alpha']:>4.2f} "
              f"{bs['obs_brier']:>8.4f} {ci:>18} {dci:>18} {bs['pct_boot_beats_br']:>9.1%}")

    print()
    print(f"Baselines: always_0.5 = {all_rows[0]['bs']['bl_05']:.4f}, "
          f"always_base_rate = {bl_br:.4f}")
    print()

    # detail on top 3
    print("--- Top 3 detail ---")
    for r in all_rows[:3]:
        bs, kf = r["bs"], r["kf"]
        print(f"\n{r['model']} / {r['prompt']}  (α={r['alpha']:.2f})")
        print(f"  Brier: {bs['obs_brier']:.4f}  95% CI: {bs['brier_ci']}")
        print(f"  Δ vs 0.5:      {bs['delta_vs_05_ci']}  P(win)={bs['pct_boot_beats_05']:.1%}")
        print(f"  Δ vs base_rate: {bs['delta_vs_br_ci']}  P(win)={bs['pct_boot_beats_br']:.1%}")
        print(f"  {kf['k']}-fold CV: mean test Brier = {kf['mean_test_brier']:.4f}  "
              f"α picks = {kf['alphas_chosen']}")


if __name__ == "__main__":
    main()

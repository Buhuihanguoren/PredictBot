"""
markets_ci.py — Bootstrap 95% CI on the markets-only Brier subset.

DeepSeek's review flagged the "markets-only 0.141" headline as needing a
confidence interval. This script bootstrap-resamples the market-source
subset across all four LOOCV weeks, applies per-source priors from
priors.json, and reports median + 2.5% / 97.5% percentiles.

Markets = {manifold, metaculus, polymarket, infer} — the four ForecastBench
sources where humans are actively trading or consensus-voting.

Usage:
    python -m predictbot markets-ci
    python -m predictbot markets-ci --n-boot 10000 --seed 1
    python -m predictbot markets-ci --json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from predictbot.eval._common import ROOT, _brier, shrunk

RESULTS_DIR = ROOT / "results"
PRIORS_PATH = ROOT / "predictbot" / "eval" / "priors.json"
MARKET_SOURCES = {"manifold", "metaculus", "polymarket", "infer"}


def _load_loocv_rows() -> list[dict]:
    """Load rows from all non-prospective forecastbench_all_ctx*.json files."""
    files = sorted(RESULTS_DIR.glob("forecastbench_all_ctx*.json"))
    files = [p for p in files if "prospective" not in p.name]
    rows: list[dict] = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.extend(r for r in d.get("rows", []) if r.get("resolved_to") is not None)
    return rows


def _apply_priors(rows: list[dict], priors: dict) -> list[tuple[float, float, str]]:
    """Return (p_adjusted, y, source) triples after applying per-source shrinkage.

    p_clamped is already in the row (computed at bench time); here we re-shrink
    toward the per-source prior using the alpha/prior from priors.json. If the
    source isn't in the table, fall back to the global (alpha, prior).
    """
    src_map = priors.get("priors", {})
    fb = priors.get("fallback", {"alpha": 0.5, "prior": 0.39})
    out: list[tuple[float, float, str]] = []
    for r in rows:
        src = r.get("source", "")
        sp = src_map.get(src, fb)
        alpha = float(sp["alpha"])
        prior = float(sp["prior"])
        p_c = float(r.get("p_clamped", r.get("p_model", 0.5)))
        p_adj = shrunk(p_c, prior, alpha)
        y = float(r["resolved_to"])
        out.append((p_adj, y, src))
    return out


def _brier_mean(samples: list[tuple[float, float, str]]) -> float:
    return sum(_brier(p, y) for p, y, _ in samples) / len(samples)


def bootstrap(
    samples: list[tuple[float, float, str]],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Return {'median', 'ci_low', 'ci_high', 'mean', 'n_boot'} for Brier."""
    if not samples:
        raise ValueError("no samples to bootstrap")
    rng = random.Random(seed)
    n = len(samples)
    scores: list[float] = []
    for _ in range(n_boot):
        resample = [samples[rng.randrange(n)] for _ in range(n)]
        scores.append(_brier_mean(resample))
    scores.sort()
    return {
        "n_samples": n,
        "n_boot": n_boot,
        "brier_point": round(_brier_mean(samples), 4),
        "brier_median": round(scores[n_boot // 2], 4),
        "brier_ci_low": round(scores[int(n_boot * 0.025)], 4),
        "brier_ci_high": round(scores[int(n_boot * 0.975)], 4),
    }


def _print_report(overall: dict, markets: dict, per_src: dict) -> None:
    def row(label: str, r: dict) -> None:
        print(
            f"  {label:<14}{r['n_samples']:>5}  "
            f"{r['brier_point']:.4f}   "
            f"95% CI [{r['brier_ci_low']:.4f}, {r['brier_ci_high']:.4f}]"
        )

    print()
    print("Bootstrap 95% CI on Brier (per-source priors from priors.json)")
    print(f"  n_boot={overall['n_boot']}")
    print()
    print(f"  {'Slice':<14}{'n':>5}  {'Brier':>6}   95% CI")
    print(f"  {'-'*52}")
    row("all", overall)
    row("markets-only", markets)
    print(f"  {'-'*52}")
    for src in sorted(per_src):
        row(src, per_src[src])
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap 95% CI on markets-only Brier")
    ap.add_argument("--n-boot", type=int, default=5000,
                    help="Number of bootstrap resamples (default: 5000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="Machine-readable output")
    args = ap.parse_args()

    if not PRIORS_PATH.exists():
        raise FileNotFoundError(f"priors.json not found at {PRIORS_PATH}")
    priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))

    rows = _load_loocv_rows()
    if not rows:
        raise RuntimeError(
            "No LOOCV rows found in results/. Expected one or more "
            "forecastbench_all_ctx*.json files (non-prospective)."
        )

    samples = _apply_priors(rows, priors)
    overall = bootstrap(samples, n_boot=args.n_boot, seed=args.seed)

    market_samples = [s for s in samples if s[2] in MARKET_SOURCES]
    markets = bootstrap(market_samples, n_boot=args.n_boot, seed=args.seed)

    per_src: dict[str, dict] = {}
    by_src: dict[str, list] = {}
    for s in samples:
        by_src.setdefault(s[2], []).append(s)
    for src, ss in by_src.items():
        if len(ss) >= 10:
            per_src[src] = bootstrap(ss, n_boot=args.n_boot, seed=args.seed)

    if args.json:
        print(json.dumps({"overall": overall, "markets": markets, "per_source": per_src}, indent=2))
    else:
        _print_report(overall, markets, per_src)


if __name__ == "__main__":
    main()

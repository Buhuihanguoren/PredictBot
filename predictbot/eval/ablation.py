"""
ablation.py — Compare two bench-fb runs (e.g. with-context vs without-context).

One of DeepSeek's review points was that the reported Brier 0.186 doesn't
isolate the contribution of web search vs. the base model vs. calibration.
Running bench-fb twice on the same week — once with `--no-context`, once
without — and diffing the result JSONs answers that cleanly.

Usage:
    # 1. Run the two conditions on one week (GPU, ~1 hour each)
    python -m predictbot bench-fb --sources all \\
        --questions eval_data/forecastbench/2026-03-29-llm.json \\
        --resolutions eval_data/forecastbench/2026-03-29_resolution.json
    # -> results/forecastbench_all_ctx_<timestamp>.json

    python -m predictbot bench-fb --sources all --no-context \\
        --questions eval_data/forecastbench/2026-03-29-llm.json \\
        --resolutions eval_data/forecastbench/2026-03-29_resolution.json
    # -> results/forecastbench_all_nocontext_<timestamp>.json

    # 2. Compare
    python -m predictbot ablation \\
        --with-context  results/forecastbench_all_ctx_<ts>.json \\
        --without-context results/forecastbench_all_nocontext_<ts>.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _brier(p: float, y: float) -> float:
    return (p - y) ** 2


def _load_rows(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in d.get("rows", []) if r.get("resolved_to") is not None]


def _by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows if "id" in r}


def compare(with_ctx: list[dict], without_ctx: list[dict]) -> dict:
    """Return overall + per-source Brier deltas on the intersection of IDs."""
    a = _by_id(with_ctx)
    b = _by_id(without_ctx)
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError(
            "No overlapping ids between the two runs. Did you run both on the same week?"
        )

    per_src_with: dict[str, list[float]] = defaultdict(list)
    per_src_without: dict[str, list[float]] = defaultdict(list)
    all_with, all_without = [], []

    for qid in common:
        ra, rb = a[qid], b[qid]
        y = float(ra["resolved_to"])
        bw = _brier(float(ra["p_model"]), y)
        bwo = _brier(float(rb["p_model"]), y)
        src = ra.get("source", "unknown")
        per_src_with[src].append(bw)
        per_src_without[src].append(bwo)
        all_with.append(bw)
        all_without.append(bwo)

    def _mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    rows = []
    for src in sorted(per_src_with):
        bw, bwo = _mean(per_src_with[src]), _mean(per_src_without[src])
        rows.append({
            "source": src,
            "n": len(per_src_with[src]),
            "brier_with_context": round(bw, 4),
            "brier_without_context": round(bwo, 4),
            "delta": round(bw - bwo, 4),
        })

    return {
        "n": len(common),
        "overall": {
            "brier_with_context": round(_mean(all_with), 4),
            "brier_without_context": round(_mean(all_without), 4),
            "delta": round(_mean(all_with) - _mean(all_without), 4),
        },
        "per_source": rows,
    }


def _print_report(report: dict) -> None:
    print()
    print(f"Overlapping questions: {report['n']}")
    o = report["overall"]
    print()
    print(f"  {'Condition':<25}{'Brier':>10}")
    print(f"  {'-'*35}")
    print(f"  {'with context':<25}{o['brier_with_context']:>10.4f}")
    print(f"  {'without context':<25}{o['brier_without_context']:>10.4f}")
    print(f"  {'delta (with - without)':<25}{o['delta']:>10.4f}")
    print()
    print(f"  {'Source':<14}{'n':>5}{'With':>10}{'Without':>10}{'Δ':>10}")
    print(f"  {'-'*49}")
    for r in report["per_source"]:
        print(
            f"  {r['source']:<14}{r['n']:>5}"
            f"{r['brier_with_context']:>10.4f}"
            f"{r['brier_without_context']:>10.4f}"
            f"{r['delta']:>10.4f}"
        )
    print()
    if o["delta"] < 0:
        print(f"  → Web context reduces Brier by {-o['delta']:.4f} on this slice.")
    elif o["delta"] > 0:
        print(f"  → Web context INCREASES Brier by {o['delta']:.4f} (model better without it).")
    else:
        print("  → No measurable difference from web context.")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare with-context vs without-context bench-fb runs")
    ap.add_argument("--with-context", required=True, type=Path,
                    help="Path to bench-fb JSON run with web context enabled")
    ap.add_argument("--without-context", required=True, type=Path,
                    help="Path to bench-fb JSON run with --no-context")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args()

    with_rows = _load_rows(args.with_context)
    without_rows = _load_rows(args.without_context)
    report = compare(with_rows, without_rows)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)


if __name__ == "__main__":
    main()

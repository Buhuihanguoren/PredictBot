"""
bench_forecastbench.py — run PredictBot on ForecastBench resolved questions.

ForecastBench (github.com/forecastingresearch/forecastbench-datasets) publishes
weekly LLM question sets + resolutions. Each resolution row has resolved_to
in {0, 1}. Each question has a freeze_datetime_value = market/consensus value
at the time the question was frozen — use it as the "market baseline" to beat.

Usage:
    # Quick run on 44 market-sourced questions (manifold/metaculus/polymarket/infer)
    python -m predictbot.eval.bench_forecastbench --sources markets

    # All 289 resolved binary questions
    python -m predictbot.eval.bench_forecastbench --sources all

    # First N questions only (smoke test)
    python -m predictbot.eval.bench_forecastbench --sources markets --n 5

    # No context (pure model prior)
    python -m predictbot.eval.bench_forecastbench --sources markets --no-context
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from predictbot.eval._common import RESULTS_DIR, ROOT, _brier, _log_loss, shrunk
from predictbot.predict import PROD_ALPHA, PROD_BASE_RATE, PROD_CLAMP, Predictor

FB_DIR = ROOT / "eval_data" / "forecastbench"
DEFAULT_QUESTIONS = FB_DIR / "2026-03-29-llm.json"
DEFAULT_RESOLUTIONS = FB_DIR / "2026-03-29_resolution.json"

MARKET_SOURCES = {"manifold", "metaculus", "polymarket", "infer"}
DATA_SOURCES = {"acled", "dbnomics", "fred", "wikipedia", "yfinance"}


def _coerce_freeze(raw) -> float:
    try:
        return float(raw) if raw not in (None, "") else 0.5
    except (TypeError, ValueError):
        return 0.5


def load_resolved(questions_path: Path, resolutions_path: Path) -> list[dict]:
    """Join question set + resolution set on id, return resolved rows.

    Substitutes {resolution_date} and {forecast_due_date} in question text.
    """
    qdoc = json.loads(questions_path.read_text(encoding="utf-8"))
    rdoc = json.loads(resolutions_path.read_text(encoding="utf-8"))
    forecast_due_date = qdoc["forecast_due_date"]
    qs_by_id = {q["id"]: q for q in qdoc["questions"]}

    rows: list[dict] = []
    for r in rdoc["resolutions"]:
        if not r.get("resolved"):
            continue
        q = qs_by_id.get(r["id"])
        if q is None:
            continue
        text = q["question"]
        # Data-series questions have {resolution_date}/{forecast_due_date} placeholders
        text = text.replace("{resolution_date}", r.get("resolution_date", ""))
        text = text.replace("{forecast_due_date}", forecast_due_date)
        rows.append({
            "id": r["id"],
            "source": r["source"],
            "question": text,
            "resolution_date": r.get("resolution_date"),
            "resolved_to": float(r["resolved_to"]),
            "freeze_value": _coerce_freeze(q.get("freeze_datetime_value")),
        })
    return rows


def load_prospective(questions_path: Path) -> list[dict]:
    """Load an unresolved question set (no resolution file).

    Emits ONE row per question. For data-series questions with multiple
    resolution_dates, uses the earliest (nearest-term) date for the
    {resolution_date} placeholder substitution — that's the next
    ForecastBench will actually score. The full resolution_dates list is
    preserved so downstream scoring can match any of them.
    """
    qdoc = json.loads(questions_path.read_text(encoding="utf-8"))
    forecast_due_date = qdoc["forecast_due_date"]
    rows: list[dict] = []
    for q in qdoc["questions"]:
        res_dates = q.get("resolution_dates")
        if isinstance(res_dates, list) and res_dates:
            primary = res_dates[0]
            all_dates = list(res_dates)
        else:
            primary = None
            all_dates = []
        text = q["question"]
        text = text.replace("{resolution_date}", primary or "")
        text = text.replace("{forecast_due_date}", forecast_due_date)
        rows.append({
            "id": q["id"],
            "source": q["source"],
            "question": text,
            "resolution_date": primary,
            "resolution_dates": all_dates,
            "resolved_to": None,
            "freeze_value": _coerce_freeze(q.get("freeze_datetime_value")),
        })
    return rows


def filter_rows(rows: list[dict], sources_arg: str, n_limit: int | None) -> list[dict]:
    if sources_arg == "markets":
        keep = [r for r in rows if r["source"] in MARKET_SOURCES]
    elif sources_arg == "data":
        keep = [r for r in rows if r["source"] in DATA_SOURCES]
    elif sources_arg == "all":
        keep = list(rows)
    else:
        wanted = {s.strip() for s in sources_arg.split(",")}
        keep = [r for r in rows if r["source"] in wanted]
    if n_limit is not None:
        keep = keep[:n_limit]
    return keep


def summarize(rows: list[dict], pred_key: str) -> dict:
    """Compute Brier/log-loss/mean-p over rows, using row[pred_key] as probability."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    brier = sum(_brier(r[pred_key], r["resolved_to"]) for r in rows) / n
    ll = sum(_log_loss(r[pred_key], r["resolved_to"]) for r in rows) / n
    mean_p = sum(r[pred_key] for r in rows) / n
    return {
        "n": n,
        "brier": round(brier, 4),
        "log_loss": round(ll, 4),
        "mean_p": round(mean_p, 4),
    }


def per_source_breakdown(rows: list[dict], pred_key: str) -> dict[str, dict]:
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    return {s: summarize(rs, pred_key) for s, rs in sorted(by_src.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--resolutions", type=Path, default=DEFAULT_RESOLUTIONS)
    ap.add_argument(
        "--sources",
        default="markets",
        help="'markets' | 'data' | 'all' | comma list e.g. 'manifold,polymarket'",
    )
    ap.add_argument("--n", type=int, default=None, help="Limit N (after filter)")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument(
        "--no-priors",
        action="store_true",
        help="Disable per-source priors (use global defaults instead)",
    )
    ap.add_argument(
        "--prospective",
        action="store_true",
        help="Question set has no resolutions yet — predict only, no scoring",
    )
    args = ap.parse_args()

    if args.prospective:
        all_rows = load_prospective(args.questions)
    else:
        all_rows = load_resolved(args.questions, args.resolutions)
    rows = filter_rows(all_rows, args.sources, args.n)
    n = len(rows)
    if n == 0:
        print("No rows after filter — nothing to do.")
        return

    # Label distribution (prospective → unknown)
    from collections import Counter
    src_counts = Counter(r["source"] for r in rows)
    if args.prospective:
        print(f"ForecastBench slice: n={n}  (prospective — no resolutions yet)")
        print(f"Sources: {dict(src_counts)}")
        ys: list[float] = []
        base_rate = float("nan")
        bl_05 = float("nan")
        bl_br = float("nan")
        market_brier = float("nan")
    else:
        ys = [r["resolved_to"] for r in rows]
        base_rate = sum(ys) / n
        print(f"ForecastBench slice: n={n}  YES={sum(ys):.0f}  base_rate={base_rate:.3f}")
        print(f"Sources: {dict(src_counts)}")
        bl_05 = sum(_brier(0.5, y) for y in ys) / n
        bl_br = sum(_brier(base_rate, y) for y in ys) / n
        market_brier = sum(_brier(r["freeze_value"], r["resolved_to"]) for r in rows) / n
        print(f"Baselines: always_0.5={bl_05:.4f}  always_base_rate={bl_br:.4f}  "
              f"freeze_value(market)={market_brier:.4f}")

    # Run predictor — pass source so per-source priors apply
    predictor = Predictor(
        use_context=not args.no_context,
        use_priors=not args.no_priors,
    )
    t0 = time.time()
    running_brier = 0.0
    try:
        for i, row in enumerate(rows, 1):
            pred = predictor.predict(row["question"], source=row["source"])
            p_model = pred["p_shrunk"]
            row["p_raw"] = pred["p_raw"]
            row["p_clamped"] = pred["p_clamped"]
            row["p_model"] = p_model
            row["alpha_used"] = pred["alpha"]
            row["prior_used"] = pred["base_rate"]
            row["reasoning"] = pred["reasoning"][:200]
            row["context_used"] = pred["context_used"]
            if not args.prospective:
                running_brier += _brier(p_model, row["resolved_to"])
            if i % 5 == 0 or i == n:
                if args.prospective:
                    print(f"  {i}/{n}  last: p={p_model:.2f} ({row['source']})")
                else:
                    print(f"  {i}/{n}  running Brier={running_brier/i:.4f}  "
                          f"last: p={p_model:.2f} y={row['resolved_to']:.0f} "
                          f"({row['source']})")
    finally:
        predictor.close()
    elapsed = time.time() - t0

    if args.prospective:
        # Prospective mode: save predictions and exit. No scoring.
        ts = datetime.now().strftime("%Y-%m-%d_%H%M")
        tag = args.sources.replace(",", "-")
        ctx_tag = "nocontext" if args.no_context else "ctx"
        priors_tag = "nopriors" if args.no_priors else "priors"
        out_path = RESULTS_DIR / f"forecastbench_prospective_{tag}_{ctx_tag}_{priors_tag}_{ts}.json"
        out = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": "prospective",
            "questions_file": str(args.questions),
            "sources_filter": args.sources,
            "n_rows": n,
            "use_context": not args.no_context,
            "use_priors": not args.no_priors,
            "predictor": {
                "default_alpha": PROD_ALPHA,
                "default_base_rate_prior": PROD_BASE_RATE,
                "clamp": list(PROD_CLAMP),
            },
            "elapsed_s": round(elapsed, 1),
            "rows": rows,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print()
        print(f"Saved prospective predictions: {out_path}")
        print(f"Elapsed: {elapsed/60:.1f} min")
        print("Score later by joining on id with a resolution file.")
        return

    model_summary = summarize(rows, "p_model")
    market_summary = summarize(rows, "freeze_value")
    model_by_src = per_source_breakdown(rows, "p_model")
    market_by_src = per_source_breakdown(rows, "freeze_value")

    print()
    print("=" * 70)
    print(f"  PredictBot  Brier = {model_summary['brier']}   LL = {model_summary['log_loss']}")
    print(f"  Market      Brier = {market_summary['brier']}   LL = {market_summary['log_loss']}")
    print(f"  base_rate   Brier = {round(bl_br, 4)}")
    print(f"  always_0.5  Brier = {round(bl_05, 4)}")
    delta = market_summary["brier"] - model_summary["brier"]
    print(f"  delta (market - us) = {delta:+.4f}  "
          f"({'we beat market' if delta > 0 else 'market beats us'})")
    print("=" * 70)

    print("\nPer-source (PredictBot vs market):")
    for src in sorted(model_by_src):
        m = model_by_src[src]
        k = market_by_src[src]
        print(f"  {src:10s}  n={m['n']:3d}  ours={m['brier']:.4f}  "
              f"market={k['brier']:.4f}  delta={k['brier']-m['brier']:+.4f}")

    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    tag = args.sources.replace(",", "-")
    ctx_tag = "nocontext" if args.no_context else "ctx"
    priors_tag = "nopriors" if args.no_priors else "priors"
    out_path = RESULTS_DIR / f"forecastbench_{tag}_{ctx_tag}_{priors_tag}_{ts}.json"
    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "questions_file": str(args.questions),
        "resolutions_file": str(args.resolutions),
        "sources_filter": args.sources,
        "n_rows": n,
        "base_rate": round(base_rate, 4),
        "use_context": not args.no_context,
        "use_priors": not args.no_priors,
        "predictor": {
            "default_alpha": PROD_ALPHA,
            "default_base_rate_prior": PROD_BASE_RATE,
            "clamp": list(PROD_CLAMP),
        },
        "baselines": {
            "always_0.5": round(bl_05, 4),
            "always_base_rate": round(bl_br, 4),
            "market_freeze_value": round(market_brier, 4),
        },
        "summary": {
            "predictbot": model_summary,
            "market": market_summary,
        },
        "per_source": {
            "predictbot": model_by_src,
            "market": market_by_src,
        },
        "elapsed_s": round(elapsed, 1),
        "rows": rows,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")
    print(f"Elapsed: {elapsed/60:.1f} min")


def rescore(predictions_path: Path, resolutions_path: Path) -> None:
    """Join a saved prospective JSON with a resolution file and compute Brier.

    Usage:
        python -m predictbot rescore \\
            --predictions results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json \\
            --resolutions eval_data/forecastbench/2026-04-12_resolution_set.json
    """
    pred_doc = json.loads(predictions_path.read_text(encoding="utf-8"))
    res_doc = json.loads(resolutions_path.read_text(encoding="utf-8"))

    # Build resolution lookup: id → resolved_to (only resolved=True rows)
    res_map = {
        r["id"]: float(r["resolved_to"])
        for r in res_doc["resolutions"]
        if r.get("resolved") and r.get("resolved_to") is not None
    }

    rows = pred_doc["rows"]
    scored = []
    for r in rows:
        if r["id"] in res_map:
            scored.append({**r, "resolved_to": res_map[r["id"]]})

    n = len(scored)
    if n == 0:
        print("No rows matched between predictions and resolutions.")
        print(f"  predictions n={len(rows)}, resolutions n={len(res_map)}")
        return

    ys = [r["resolved_to"] for r in scored]
    base_rate = sum(ys) / n
    bl_05 = sum(_brier(0.5, y) for y in ys) / n
    bl_br = sum(_brier(base_rate, y) for y in ys) / n
    model_brier = sum(_brier(r["p_model"], r["resolved_to"]) for r in scored) / n

    print(f"Scored {n} / {len(rows)} predictions (matched to resolutions)")
    print(f"Base rate: {base_rate:.3f}  YES={sum(ys):.0f}")
    print()
    print(f"  PredictBot  Brier = {model_brier:.4f}")
    print(f"  always_base Brier = {bl_br:.4f}")
    print(f"  always_0.5  Brier = {bl_05:.4f}")

    # Per-source breakdown
    by_src: dict[str, list] = defaultdict(list)
    for r in scored:
        by_src[r["source"]].append(r)
    print("\nPer-source:")
    for src, rs in sorted(by_src.items()):
        b = sum(_brier(r["p_model"], r["resolved_to"]) for r in rs) / len(rs)
        print(f"  {src:10s}  n={len(rs):3d}  brier={b:.4f}")


def rescore_main() -> None:
    ap = argparse.ArgumentParser(
        description="Score a saved prospective JSON against a resolution file."
    )
    ap.add_argument("--predictions", type=Path, required=True,
                    help="Prospective bench JSON (saved before resolutions)")
    ap.add_argument("--resolutions", type=Path, required=True,
                    help="ForecastBench resolution JSON")
    args = ap.parse_args()
    rescore(args.predictions, args.resolutions)


if __name__ == "__main__":
    main()

"""
PredictBot — unified CLI entry point.

Commands:
    predict     Run predictor on one question (or interactive mode)
    web         Launch Gradio web UI on http://localhost:7860
    bench-fb    Run ForecastBench eval
    rescore     Score a saved prospective JSON against a resolution file
    validate    Bootstrap CI + k-fold on bench JSON (old curated format)
    multiweek   Aggregate multi-week ForecastBench results
    ablation    Compare with-context vs without-context bench-fb runs
    markets-ci  Bootstrap 95% CI on the markets-only subset

Examples:
    python -m predictbot predict "Will it rain in London tomorrow?"
    python -m predictbot web
    python -m predictbot bench-fb --sources markets --n 20
    python -m predictbot rescore \\
        --predictions results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json \\
        --resolutions eval_data/forecastbench/2026-04-12_resolution_set.json
"""

import sys


HELP = """\
PredictBot - local LLM forecaster for yes/no questions.

Usage: python -m predictbot <command> [args]

Commands:
  predict     Run predictor on one question (interactive if no question given)
  web         Launch Gradio web UI on http://localhost:7860
  bench-fb    Run ForecastBench eval
  rescore     Score saved prospective predictions against a resolution file
  validate    Bootstrap CI + k-fold on bench JSON (old curated format)
  multiweek   Aggregate multi-week ForecastBench results
  ablation    Compare with-context vs without-context bench-fb runs
  markets-ci  Bootstrap 95% CI on the markets-only subset

Examples:
  python -m predictbot predict "Will it rain in London tomorrow?"
  python -m predictbot web
  python -m predictbot bench-fb --sources markets --n 20
  python -m predictbot rescore --predictions results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json --resolutions eval_data/forecastbench/2026-04-12_resolution_set.json
"""


def main() -> None:
    if len(sys.argv) < 2:
        print(HELP)
        sys.exit(0)

    cmd = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]

    if cmd in ("predict", "p"):
        from predictbot.predict import main as predict_main
        predict_main()
    elif cmd in ("web", "ui", "gui"):
        from predictbot.web import main as web_main
        web_main()
    elif cmd == "bench-fb":
        from predictbot.eval.bench_forecastbench import main as bench_main
        bench_main()
    elif cmd == "rescore":
        from predictbot.eval.bench_forecastbench import rescore_main
        rescore_main()
    elif cmd == "validate":
        from predictbot.eval.validate import main as validate_main
        validate_main()
    elif cmd == "multiweek":
        from predictbot.eval.multi_week_analysis import main as mw_main
        mw_main()
    elif cmd == "ablation":
        from predictbot.eval.ablation import main as ablation_main
        ablation_main()
    elif cmd in ("markets-ci", "markets_ci"):
        from predictbot.eval.markets_ci import main as markets_ci_main
        markets_ci_main()
    elif cmd in ("-h", "--help", "help"):
        print(HELP)
    else:
        print(f"Unknown command: {cmd}")
        print(HELP)
        sys.exit(1)


if __name__ == "__main__":
    main()

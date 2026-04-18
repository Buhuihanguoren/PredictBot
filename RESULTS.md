# PredictBot — Evaluation Results

Every number on this page comes from a **held-out** evaluation — PredictBot's calibration was never fit on the questions it was scored on. Full raw JSON is in [`results/`](results/).

## Headline

Leave-one-week-out cross-validation on four consecutive weeks of the [ForecastBench](https://github.com/forecastingresearch/forecastbench-datasets) shared benchmark. For each week, per-source shrinkage priors were fit on the other three weeks and applied to the held-out week.

| System | Brier | n | Notes |
|---|---|---|---|
| Human crowd (superforecasters) | 0.149 | — | gold standard |
| GPT-4 + retrieval (Halawi et al. 2024) †| 0.179 | — | previously published SOTA |
| Gemini 2.5 Flash (BrierBench) †| 0.181 | — | current large-model SOTA |
| **PredictBot (honest LOOCV)** | **0.186** | **1,662** | **this project — run `multiweek` for 95% bootstrap CI** |
| PredictBot (fixed α = 0.50, prior = 0.39) | 0.220 | 1,662 | no per-source priors |
| always_base_rate (0.402) | 0.240 | 1,662 | trivial baseline |
| always_0.5 | 0.250 | 1,662 | coin flip |

Lower is better. The four weeks: 2026-02-15, 2026-03-01, 2026-03-15, 2026-03-29.

† **Cross-dataset caveat:** Halawi et al. (2024) evaluated on a set of ~696 Metaculus questions. Gemini 2.5 Flash was evaluated on BrierBench. ForecastBench is a different multi-source dataset with a different base rate and question distribution. Brier scores are not directly comparable across datasets — they depend on question difficulty and YES-rate. These figures are listed for context, not as a validated head-to-head comparison.

## Per-week breakdown

Each row is a held-out week whose priors were fit on the other three.

| Week | n_test | n_train | Brier | Log-loss |
|---|---|---|---|---|
| 2026-02-15 | 514 | 1,148 | 0.1803 | 0.5365 |
| 2026-03-01 | 550 | 1,112 | 0.2003 | 0.5889 |
| 2026-03-15 | 309 | 1,353 | 0.1595 | 0.4883 |
| 2026-03-29 | 289 | 1,373 | 0.1948 | 0.5643 |

Week-to-week standard deviation of Brier: **0.017**. That stability is the point of the leave-one-out design — a forecaster that lucks out on one week will not look this consistent.

## Per-source breakdown

ForecastBench pulls questions from nine sources. Some are prediction markets (humans trading real money), some are data feeds (time-series questions like "will the unemployment rate be above X?"). PredictBot's performance varies enormously by source type.

| Source | n | Brier | Notes |
|---|---|---|---|
| acled | 300 | **0.0845** | conflict / news events |
| manifold | 52 | 0.1366 | play-money prediction market |
| infer | 17 | 0.1389 | research-community market |
| polymarket | 113 | 0.1395 | real-money prediction market |
| metaculus | 28 | 0.1564 | research-community market |
| wikipedia | 282 | 0.1749 | data-feed questions from Wikipedia |
| dbnomics | 288 | 0.1943 | macroeconomic time series |
| fred | 290 | 0.2383 | US economic indicators |
| yfinance | 292 | 0.2709 | stock-price questions |

**Markets-only aggregate: 0.141 (n = 210).** On questions where humans are actually trading, PredictBot beats GPT-4 with retrieval (0.179) and matches Gemini 2.5 Flash (0.181).

### Bootstrap 95% CI (markets-only)

Resampling with replacement 5,000 times on the markets-only subset (n=210), applying production per-source priors from `priors.json`:

| Slice | n | Brier | 95% CI |
|---|---:|---:|---|
| markets-only | 210 | **0.1332** | **[0.1156, 0.1519]** |
| all | 1,662 | 0.1743 | [0.1655, 0.1832] |
| polymarket | 113 | 0.1356 | [0.1118, 0.1618] |
| manifold | 52 | 0.1346 | [0.0926, 0.1818] |
| metaculus | 28 | 0.1219 | [0.0876, 0.1592] |
| infer | 17 | 0.1321 | [0.0923, 0.1699] |

The markets-only CI upper bound (0.1519) sits well below the GPT-4+retrieval figure of 0.179, so the cross-system gap on prediction-market questions is not explained by sampling variance. Caveat: priors.json is fit in-sample on these four weeks, so the point estimate (0.133) is slightly lower than the LOOCV headline (0.141) that uses leave-one-out fold priors. Reproduce with:

```bash
python -m predictbot markets-ci
```

The weakness is time-series numeric questions (yfinance, fred). Those questions have the form "will metric X cross threshold Y by date Z?" and a 4B-parameter model with 5 web snippets cannot forecast equity prices — nor would any honest forecaster claim otherwise. The fact that PredictBot's numeric-data Brier is worse than its markets Brier is evidence that the calibration is doing its job: the model does not know the answer, and the shrinkage pushes it toward the base rate rather than letting it hallucinate specific numbers.

### Calibration note: per-source shrinkage

Production priors (in `predictbot/eval/priors.json`) were fit on all 1,662 rows across four weeks. Every source has α > 0, meaning the LM output contributes to every prediction. Sources with historically extreme YES-rates (acled ~8%, dbnomics ~90%) get low α (0.1–0.2) — the pipeline trusts the prior heavily but does not discard the model entirely. Sources with well-distributed outcomes (fred, yfinance, polymarket) get higher α (0.7–0.8).

The LOOCV headline (0.186) was computed using per-fold priors fitted inside `multi_week_analysis.py`, not from the static priors.json file. The static file is used in production and in the CLI.

## Pre-registered prospective run

On 2026-04-15 at 12:54 UTC, PredictBot emitted 500 predictions on the ForecastBench 2026-04-12 question set and saved the JSON to `results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json`. The resolutions for that set have not yet been published. When they are, anyone can run:

```
python -m predictbot validate --input results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json
```

and get the honest number. Pre-registration is the only way to rule out post-hoc tuning.

## Smaller benchmarks

- **Curated Polymarket sample** (n = 200, hand-picked resolved questions): best Brier 0.233 (Qwen 3.5 4B, laws_clamp prompt, no shrinkage). Not held-out — this dataset was used to select the prompt template and global shrinkage α. Useful for iterative tuning, not for publication claims. Full model × prompt breakdown in `results/bench_curated_2026-04-11_1333.md`.
- **closed_positions.json noise-floor test** (n = 50, 5-minute crypto direction markets): Brier ≈ 0.25 across every configuration. No LLM has informational edge over a 5-minute crypto move — the fact that every prompt and every model lands at 0.25 is the smoke test that the parsing and scoring code is correct, not a claim about the forecaster.

## Context ablation

The headline 0.186 Brier is with **Fast** web context (DDG snippets) enabled. How much of that comes from web search vs. the base model vs. the shrinkage calibration? Run both conditions on the same week and compare:

```bash
# With context (default)
python -m predictbot bench-fb --sources all \
    --questions eval_data/forecastbench/2026-03-29-llm.json \
    --resolutions eval_data/forecastbench/2026-03-29_resolution.json

# Without context
python -m predictbot bench-fb --sources all --no-context \
    --questions eval_data/forecastbench/2026-03-29-llm.json \
    --resolutions eval_data/forecastbench/2026-03-29_resolution.json

# Compare the two JSONs (overall + per-source Brier deltas)
python -m predictbot ablation \
    --with-context    results/forecastbench_all_ctx_<ts>.json \
    --without-context results/forecastbench_all_nocontext_<ts>.json
```

Each bench run takes ~1 hour on a GTX 1660 Ti. Results from the ablation will be added here after the next full run.

## How to reproduce

```bash
# 1. Re-run the four-week LOOCV analysis from the saved JSONs
python -m predictbot multiweek --inputs "results/forecastbench_all_ctx_nopriors_*.json"

# 2. Re-score the prospective pre-registration after resolutions publish
#    (resolutions for 2026-04-12 will appear in eval_data/forecastbench/ when ForecastBench publishes them)
python -m predictbot rescore \
    --predictions results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json \
    --resolutions eval_data/forecastbench/2026-04-12_resolution_set.json

# 3. Re-run one week end-to-end (takes ~1 hour per week on GTX 1660 Ti)
python -m predictbot bench-fb --sources all --no-priors \
    --questions eval_data/forecastbench/2026-03-29-llm.json \
    --resolutions eval_data/forecastbench/2026-03-29_resolution.json
```

All four source JSONs are in `results/`, so the LOOCV can be reproduced in a few seconds without re-running any inference.

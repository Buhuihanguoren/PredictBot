# PredictBot — Methodology

This page explains what actually happens when you ask PredictBot a question. If you want to poke holes in the numbers from [`RESULTS.md`](RESULTS.md), start here.

## 1. Hardware and model

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 Ti Mobile (6 GB VRAM, Turing, no Tensor Cores) |
| Model | Qwen 3.5 4B, quantized to UD-Q4_K_XL (~2.8 GB on disk, ~3.4 GB resident in VRAM during inference) |
| Backend | `llama-server.exe` from upstream [llama.cpp](https://github.com/ggml-org/llama.cpp), CUDA 13.1 build |
| Context window | 4,096 tokens (enough for the system prompt + 5 web snippets + the question + a structured reasoning chain) |
| Decoding | temperature = 0.0, greedy, seed fixed |
| Inference speed | ~15 tokens/second for a typical 800-token reasoning response → ~55 seconds per prediction |

The choice of a tiny, locally-runnable model is deliberate. The whole point of the project is that anyone with a 6 GB gaming GPU can run a calibrated forecaster without an API bill. If we wanted 0.15 Brier we would just call GPT-4 — but then the project would be "a wrapper around an API" instead of "a model you can actually own and run."

## 2. The request pipeline

Here is the exact sequence of steps for one prediction:

```
Question in
    │
    ▼
[1] (optional) DuckDuckGo search
    │    Returns 5 (title, snippet, url) tuples via the ddgs library
    ▼
[2] Build user message
    │    "Question: <q>\n\n Web context:\n  [1] ...\n  [2] ..."
    ▼
[3] llama-server /v1/chat/completions
    │    system_prompt = LAWS_REASONING_SYSTEM_PROMPT
    │    temperature=0, seed=42, max_tokens=1024
    ▼
[4] Parse the output
    │    Find "FINAL JSON:" marker, extract {"p_yes": ...} JSON
    ▼
[5] Clamp: p_clamped = max(0.05, min(0.95, p_raw))
    │
    ▼
[6] Shrink:  p_final = alpha * p_clamped + (1 - alpha) * prior
    │    alpha, prior = source-specific if source is known, else (0.50, 0.39)
    ▼
Probability + reasoning chain out
```

## 3. The system prompt

The system prompt lives at [`predictbot/eval/_common.py:LAWS_REASONING_SYSTEM_PROMPT`](predictbot/eval/_common.py). It instructs the model to emit a visible chain of thought in a fixed template:

```
BASE RATE: <one sentence on the historical base rate>

KEY FACTS:
- <most relevant fact>
- <second most relevant fact>
- <third most relevant fact>

FOR YES:
- <strongest reason>
- <second reason>

FOR NO:
- <strongest reason>
- <second reason>

ESTIMATE: <one paragraph Fermi decomposition or log-odds adjustment>

CONFIDENCE: <high | medium | low>

FINAL JSON:
{"p_yes": <0.05-0.95>, "reasoning": "<one sentence>"}
```

Plus calibration rules telling it:
- Never output below 0.05 or above 0.95
- Most questions should land between 0.20 and 0.80
- When context is sparse, stay near the 0.39 base rate with confidence=low

Everything the model writes in the BASE RATE / KEY FACTS / FOR YES / FOR NO / ESTIMATE / CONFIDENCE section is surfaced verbatim to the user. Nothing is post-processed or filtered.

**Why a visible reasoning chain?** Two reasons. First, accessibility: users can read the reasoning and decide whether the model is actually engaging with the question or just pattern-matching to the prior. Second, calibration: forcing the model to state a base rate before committing to a number measurably reduces the "confident nonsense" failure mode where 4B-parameter models anchor on 0.05 or 0.95.

## 4. Context fetching

Web context is fetched via the [`ddgs`](https://github.com/deedy5/ddgs) library (a DuckDuckGo search wrapper — no API key required). The question is used as the search query. Up to 5 results are returned, and the (title, snippet, url) for each is inlined into the user prompt in a compact format.

Failure modes:
- Rate limiting: DuckDuckGo will throttle aggressive batch runs. The bench harness catches the exception and treats the question as "no context available" rather than crashing.
- No results: The model still gets the question, just without snippets.
- Hallucinated citations: The model sometimes claims "according to source [3]" when source [3] said something different. This is a known LLM failure and the reason we show the URLs in the UI — so a human can verify.

The `--no-context` flag bypasses the search entirely, turning PredictBot into a pure base-rate + world-knowledge forecaster. On the ForecastBench multi-week eval, no-context Brier is ~0.21 vs context-on at 0.186.

**Deep-context mode (`--deep-context`)** is an optional upgrade that takes the DDG URLs, then uses [Camoufox](https://github.com/daijro/camoufox) (a stealth Firefox fork driven by Playwright) to fetch and extract the full article body for each of the top 3 pages. That replaces 280-char snippets with ~2000 chars of real content per page, at a cost of ~5–10s extra latency and ~300 MB RAM while the browser is alive. The browser is kept alive as a module-level singleton so the launch cost is paid once per session, not per question.

Known limitation: as of Camoufox v135.0.1-beta.24, the shipped `camoufox.exe` has an embedded-manifest bug (it declares `mozglue` as a Side-by-Side assembly dependency without registering one). On most Windows 11 machines this causes `WinError 14001` when Playwright spawns the browser. `context_camoufox.py` detects this, prints a clear diagnostic, and transparently falls back to DDG snippets — so deep-context mode either works or degrades gracefully to fast mode without failing the prediction.

## 5. Calibration: the shrinkage trick

Raw language model probabilities are wildly overconfident. A naked Qwen 3.5 4B output emits 0.05 or 0.95 for most questions. That gives a Brier of ~0.28 even when the direction is right most of the time.

The fix is a one-line linear shrinkage:

```
p_final = alpha * p_model + (1 - alpha) * prior
```

Where `alpha` is how much you trust the model (0 = ignore the model, 1 = trust it fully) and `prior` is what the average question looks like — for ForecastBench, about 0.39 of questions resolve YES.

`alpha` and `prior` were fit by grid search with k-fold cross-validation across all four ForecastBench weeks (n=1,662). Global fallback: `(alpha=0.50, prior=0.39)`. Per-source `(alpha, prior)` used when source is known — see [`predictbot/eval/priors.json`](predictbot/eval/priors.json).

The fitting code lives in [`predictbot/eval/fit_priors.py`](predictbot/eval/fit_priors.py). It accepts multiple week JSONs (`--inputs`), concatenates rows, then grid-searches `alpha ∈ {0.0, 0.1, ..., 1.0}` and `prior ∈ {0.05, 0.10, ..., 0.95}` per source, picking the combination that minimizes Brier on training folds. Nothing clever — just CV.

## 6. Leave-one-week-out validation

The concern with any calibration scheme is overfitting to the tuning set. To rule this out, the headline 0.186 number is computed by rotating four weeks of ForecastBench:

```
for held_out_week in [2026-02-15, 2026-03-01, 2026-03-15, 2026-03-29]:
    train = all weeks except held_out_week
    fit (alpha, prior) per source on train
    score held_out_week with those frozen priors
    collect the predictions
aggregate over all 1,662 predictions → Brier 0.1856
```

Every prediction in the aggregate was scored by a model whose calibration was fit on weeks it had never seen. The per-week Brier stays in a tight [0.16, 0.20] band — a sign that the calibration generalizes rather than memorizes.

## 7. Pre-registered prospective run

In-sample and cross-validation numbers can always be accused of data snooping. The only way to fully rule it out is to commit to predictions before the resolutions exist. On 2026-04-15 at 12:54 UTC, PredictBot ran on the ForecastBench 2026-04-12 question set and saved 500 predictions to `results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json`. The resolutions publish later in 2026. When they do, re-score with:

```
python -m predictbot validate --input results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json
```

The file's `mtime` is the pre-registration timestamp. When resolutions for the 2026-04-12 set publish, score with:

```
python -m predictbot rescore \
    --predictions results/forecastbench_prospective_all_ctx_priors_2026-04-15_1254.json \
    --resolutions eval_data/forecastbench/2026-04-12_resolution_set.json
```

If the eventual Brier is far worse than the LOOCV estimate of 0.186, that is evidence of overfitting and should be reported.

## 8. Known limitations

- **4B parameters is not a lot.** Qwen 3.5 4B cannot match GPT-4 on general knowledge. It punches above its weight because of the shrinkage calibration, not because it is secretly a frontier model.
- **Time-series numeric questions are hard.** On yfinance / fred / dbnomics, Brier is 0.19 – 0.27. The shrinkage pushes these toward the prior rather than letting the model guess specific numbers, which is the right failure mode — but there is no positive signal here either.
- **DuckDuckGo context quality varies.** Some questions get directly relevant snippets, some get noise. A ~5-snippet budget is a compromise between context window, inference latency, and signal.
- **English-only.** The model handles other languages technically, but all evaluation and prompt tuning was done on English.
- **Windows / NVIDIA only (for now).** The `.bat` installers are Windows-specific. A `install.sh` + CPU/Metal fallback is on the roadmap but not implemented.

## 9. What the project is *not*

- Not a bot that places bets on a prediction market. It is a forecaster that outputs calibrated probabilities. Trading strategy is out of scope.
- Not a general-purpose LLM chat UI. It only answers yes/no questions with a probability.
- Not an API wrapper. The whole model runs in-process on your GPU. Disconnect from the internet (after the installer has finished) and it still works — you just lose the web context.
- Not a frontier-model competitor. It does not, and will not, beat GPT-4.5 on well-curated benchmarks. It is designed for "good enough to be useful, cheap enough to own."

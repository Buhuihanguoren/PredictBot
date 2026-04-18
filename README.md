# PredictBot

**Runs on a $300 secondhand gaming PC. No cloud. No API key. No subscription. Model inference runs on your machine — choose Off mode for fully air-gapped operation.**

Ask PredictBot any yes/no question and it returns a calibrated probability with a visible chain of reasoning. Tested on 1,662 held-out forecasting questions — not a demo.

> I didn't train a new model. I built the calibration pipeline that makes a 4B local model competitive with GPT-4 + retrieval on structured forecasting.

| System | Brier score | Notes |
|---|---|---|
| Human crowd (superforecasters) | 0.149 | gold standard |
| GPT-4 + retrieval (Halawi et al. 2024) * | 0.179 | different dataset — see note |
| Gemini 2.5 Flash (BrierBench) * | 0.181 | different dataset — see note |
| **PredictBot (full set, honest)** | **0.186** | this project, 1,662 held-out questions |
| **PredictBot (markets only)** | **0.141** | 210 prediction-market questions |
| always-base-rate baseline | 0.240 | |
| always-0.5 baseline | 0.250 | |

Lower is better. All 1,662 questions, not filtered. Leave-one-week-out cross-validation on [ForecastBench](https://github.com/forecastingresearch/forecastbench-datasets) weeks 2026-02-15 through 2026-03-29. Full breakdown in [`RESULTS.md`](RESULTS.md).

\* GPT-4 and Gemini numbers are from different datasets (Metaculus and BrierBench respectively). Brier scores are not directly comparable across datasets. Listed for context.

---

## Privacy: what leaves your machine

| Mode | Network calls |
|---|---|
| **Off (fully local)** | None. Zero. Air-gap safe. |
| **Fast (DDG snippets)** | Question text → DuckDuckGo servers. Snippets returned. |
| **Deep (Camoufox)** | Question text → DDG, then page fetches per result URL. |

Model inference always runs locally. Choose **Off** mode if privacy matters more than fresh context.

---

## What makes this different

**It runs locally.** No OpenAI key, no API bills. The model runs on your GPU. You control the context mode, including fully offline with zero network calls.

**It is calibrated.** Raw language-model probabilities are wildly overconfident. PredictBot shrinks every output toward a measured base rate (α = 0.50, prior = 0.39), using per-source priors fit by cross-validation. That single trick is the difference between a 0.25 Brier and a 0.19 Brier. GPT-4 with no calibration scores ~0.21+ on the same set.

**It shows its reasoning.** Every prediction comes with a visible chain of thought, the model writes every word, nothing is scripted or templated:

> **BASE RATE:** ~0.05. Historically a third-party candidate has only exceeded 5% of the popular vote twice in the last century (1960, 1992).
>
> **FOR YES / FOR NO:** …
>
> **ESTIMATE:** …  **CONFIDENCE:** medium
>
> **FINAL JSON:** `{"p_yes": 0.05, "reasoning": "historically rare"}`

**It is calibrated and honest.** Headline numbers from leave-one-week-out validation, every score came from a model whose priors were fit on weeks it never saw. No post-hoc tuning. The chart below shows calibration across all 1,662 held-out questions: when PredictBot says 60%, it's right about 60% of the time.

![Calibration reliability diagram](docs/calibration.png)

*Dots near the dashed diagonal = well-calibrated. Shrinkage intentionally clusters predictions toward 39–50% to avoid overconfidence, the same technique that takes Brier from 0.25 → 0.19. Regenerate with: `python -m predictbot.eval.calibration_plot`*

---

## Hardware requirements

| | Minimum | Tested on |
|---|---|---|
| GPU | NVIDIA, **3.4 GB VRAM** | GTX 1660 Ti Mobile (6 GB) |
| RAM | 8 GB | 16 GB |
| Disk | 4 GB free | — |
| OS | Windows 10/11 | Windows 11 |

**No CUDA toolkit install required** — the llama.cpp binary ships its own runtime.

**No NVIDIA GPU?** You can run on CPU — inference takes ~60–120 seconds per question instead of ~5–10 seconds. Use `run-cpu.bat` instead of `run.bat`.

---

## Install (Windows)

You need Python 3.10+ ([python.org](https://www.python.org/downloads/) — tick "Add python.exe to PATH").

1. Clone or download this repository.
2. Double-click **`install.bat`**.

The installer downloads `llama-server.exe`, the Qwen 3.5 4B GGUF model (~2.8 GB), and runs a smoke test. No manual steps.

## Run

**GPU (fast):** double-click **`run.bat`**

**CPU (slow but works on any machine):** double-click **`run-cpu.bat`**

A browser tab opens at `http://localhost:7860`. Type a question, press Predict.

Or from a terminal:

```
python -m predictbot predict "Will Bitcoin exceed $200,000 by end of 2027?"
```

For fully offline, zero-network prediction:

```
python -m predictbot predict "Will Bitcoin exceed $200,000 by end of 2027?" --no-context
```

---

## Command-line reference

```
python -m predictbot <command> [args]

Commands:
  predict     Run predictor on one question (interactive if no question given)
  web         Launch web UI on http://localhost:7860
  bench-fb    Run ForecastBench eval
  rescore     Score saved prospective predictions against a resolution file
  validate    Bootstrap confidence interval + k-fold on bench JSON
  multiweek   Aggregate multi-week ForecastBench results
  ablation    Compare with-context vs without-context bench-fb runs
  markets-ci  Bootstrap 95% CI on the markets-only Brier subset
```

Flags on `predict`:
- `--no-context` — skip DuckDuckGo search. Fully local. No network calls. Slower on fresh questions, still calibrated.
- `--deep-context` — fetch full page text via Camoufox (stealth browser) instead of snippets. More context, ~5–10s extra latency. Falls back to DDG if Camoufox fails.
- `--no-reasoning` — skip structured chain of thought. Faster.
- `--json` — machine-readable output
- `--slug <polymarket-slug>` — fetch question from Polymarket API (sends slug to gamma-api.polymarket.com)

Environment variables:
- `LLAMA_N_GPU_LAYERS` — number of model layers to offload to GPU (default: 99 = all). Set to `0` to force CPU.
- `DDG_TIMELIMIT` — DuckDuckGo time filter: `y` (past year, default), `m` (month), `w` (week), `d` (day), or empty for all-time.

---

## Mac / Linux

Run `install.sh`:

```
chmod +x install.sh
./install.sh
```

The script creates a `.venv`, installs Python deps, downloads the Qwen 3.5 4B GGUF model via `curl` (resumable), and looks for `llama-server` on your `PATH`. Install `llama-server` separately — one of:

- macOS: `brew install llama.cpp`
- Arch: `sudo pacman -S llama.cpp`
- Debian/Ubuntu: build from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) or grab a release binary
- Any: download from [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases)

If `llama-server` isn't on `PATH`, set `LLAMA_SERVER_PATH` to its full path. `MODEL_PATH` similarly overrides the GGUF file location.

---

## How it works

See [`METHODOLOGY.md`](METHODOLOGY.md) for the full story. Short version:

1. **Model:** Qwen 3.5 4B (Q4_K_XL quantization, ~2.8 GB on disk, ~3.4 GB VRAM). Alibaba trained it. We built the pipeline around it.
2. **Prompt:** A "laws of forecasting" system prompt, anchor on base rate, Fermi decompose, commit to a number.
3. **Context:** DuckDuckGo snippets (fast) or full page fetch via Camoufox (deep) or nothing (off).
4. **Parsing:** Model emits reasoning followed by `FINAL JSON: {"p_yes": …}`. Regex extracts it.
5. **Calibration:** Raw probability clamped to [0.05, 0.95], shrunk toward 0.39 base rate with α = 0.50. Per-source `(alpha, prior)` used when source is known (see [`predictbot/eval/priors.json`](predictbot/eval/priors.json)).

Shrinkage priors fit on ForecastBench via k-fold cross-validation — see [`RESULTS.md`](RESULTS.md).

---

## Project status

- **Working:** CLI predictor, web UI, reasoning chain, calibration, ForecastBench eval harness, multi-week leave-one-out validation, Windows + macOS + Linux installers, bootstrap-CI on the markets subset, context ablation harness, CI on GitHub Actions (Python 3.10–3.12 × ubuntu/macos/windows).
- **Pre-registered:** 500 predictions on the ForecastBench 2026-04-12 set, timestamped 2026-04-15T12:54:08 (see `"timestamp"` field in the JSON), before resolutions publish. JSON in `results/` for verification.
- **Roadmap:** broader test coverage, example prediction gallery, full context-ablation numbers once the next bench run completes.

---

## Credits

- [Qwen 3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) by Alibaba Cloud; [GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) by Unsloth
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors
- [ForecastBench](https://github.com/forecastingresearch/forecastbench-datasets) by the Forecasting Research Institute — all evaluation numbers. Question sets and resolution data used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Copyright © 2024-2025 Forecasting Research Institute.
- [Gradio](https://www.gradio.app/) for the web UI

## License

MIT — see [`LICENSE`](LICENSE). Model weights (Qwen 3.5 4B) are Apache 2.0 (Alibaba Cloud). ForecastBench question sets and resolution data are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (Forecasting Research Institute).
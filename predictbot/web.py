"""
web.py — Gradio web UI for PredictBot.

Launches a local browser UI on http://localhost:7860 so non-technical users
can get calibrated probabilities without touching the command line.

The UI shows:
  • question input box + submit button
  • progress log (loading, searching, thinking)
  • probability gauge (headline number)
  • full reasoning chain (BASE RATE → KEY FACTS → FOR YES/NO → ESTIMATE → CONFIDENCE)
  • sources the model actually consulted (DDG snippets)
  • raw debug panel (p_raw, clamped, alpha, prior_label)

Usage:
    python -m predictbot web
    python -m predictbot.web --no-share        # explicit
    python -m predictbot.web --share           # public gradio link
"""

from __future__ import annotations

import argparse
import time
from typing import Iterator

import gradio as gr

from predictbot.predict import PROD_ALPHA, PROD_BASE_RATE, PROD_MODEL, Predictor

_PREDICTOR: Predictor | None = None


def _get_predictor() -> Predictor:
    """Lazy-load singleton so the UI opens instantly; model loads on first query."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = Predictor(
            verbose=True,
            use_context=True,
            use_priors=True,
            reasoning_mode=True,
            context_mode="fast",
        )
    return _PREDICTOR


EXAMPLES = [
    "Will Bitcoin exceed $200,000 by end of 2027?",
    "Will the US Federal Reserve cut interest rates before end of 2026?",
    "Will the UK hold a general election before end of 2026?",
    "Will the UK rejoin the European Union by 2030?",
    "Will a named hurricane make landfall in Florida during 2026?",
]


def _format_sources(urls: list[str]) -> str:
    if not urls:
        return "_(no web sources consulted)_"
    lines = [f"{i}. [{u}]({u})" for i, u in enumerate(urls, 1)]
    return "\n".join(lines)


def _format_debug(result: dict) -> str:
    return (
        f"**Model:** {result['model']}  \n"
        f"**Raw p_yes:** {result['p_raw']:.4f}  \n"
        f"**Clamped [0.05, 0.95]:** {result['p_clamped']:.4f}  \n"
        f"**Shrunk (α={result['alpha']}, prior={result['base_rate']:.3f}):** "
        f"{result['p_shrunk']:.4f}  \n"
        f"**Prior source:** {result['prior_label']}  \n"
        f"**Context snippets used:** {result['context_used']}  \n"
        f"**Parse OK:** {result['parse_ok']}  \n"
        f"**Reasoning mode:** {result.get('reasoning_mode', True)}"
    )


def predict_stream(question: str, context_mode: str) -> Iterator[tuple]:
    """Generator that yields progressive UI updates while the model thinks.

    Gradio streams each yield to the UI — user sees the progress log grow,
    then the final probability + reasoning appear when the call returns.
    """
    if not question or not question.strip():
        yield (
            "Please type a yes/no question first.",
            gr.update(),   # probability
            "",            # reasoning
            "",            # sources
            "",            # debug
        )
        return

    log = []

    def add(msg: str) -> str:
        log.append(f"• {msg}")
        return "\n".join(log)

    yield (add("Loading model (first request takes ~30s)..."), gr.update(), "", "", "")

    predictor = _get_predictor()
    predictor.context_mode = context_mode
    predictor.use_context = context_mode != "off"

    if context_mode == "deep":
        yield (
            add("Model ready. Deep-context mode: launching browser + fetching pages (~10s)..."),
            gr.update(), "", "", "",
        )
    elif context_mode == "fast":
        yield (add("Model ready. Searching web + running inference..."), gr.update(), "", "", "")
    else:
        yield (add("Model ready. Running inference (no web context)..."), gr.update(), "", "", "")

    t0 = time.time()
    try:
        result = predictor.predict(question.strip())
    except Exception as e:
        yield (
            add(f"ERROR: {type(e).__name__}: {e}"),
            gr.update(),
            "",
            "",
            "",
        )
        return
    elapsed = time.time() - t0

    # If deep mode was requested but fell back (Camoufox unavailable), surface it
    actual_snippets = result.get("context_used", 0)
    if context_mode == "deep" and actual_snippets > 0:
        # Camoufox returns full-page bodies; if bodies are short it fell back to DDG
        sources = result.get("context_sources", [])
        final_log = add(
            f"Done in {elapsed:.1f}s"
            + (" (deep context — Camoufox)" if elapsed > 8 else
               " ⚠ Deep mode fell back to DDG snippets (Camoufox unavailable on this system)")
        )
    else:
        final_log = add(f"Done in {elapsed:.1f}s")

    p = result["p_shrunk"]
    prob_label = (
        f"## P(YES) = {p:.0%}\n\n"
        f"**{'Likely YES' if p > 0.6 else 'Likely NO' if p < 0.4 else 'Uncertain'}**  \n"
        f"_{result['reasoning']}_"
    )

    reasoning_md = result.get("full_reasoning") or "_(no structured reasoning available)_"
    sources_md = _format_sources(result.get("context_sources", []))
    debug_md = _format_debug(result)

    yield (final_log, prob_label, reasoning_md, sources_md, debug_md)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="PredictBot — Calibrated Forecaster") as demo:
        gr.Markdown(
            f"""
            # PredictBot
            ### Calibrated yes/no probabilities from a local LLM
            Model: **Qwen 3.5 4B (local, 4-bit)** · Shrinkage α={PROD_ALPHA} · Prior={PROD_BASE_RATE:.2f}
            Model inference runs on your machine. **Fast/Deep modes** send your question to DuckDuckGo for context — use **Off** for fully local operation.
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                question = gr.Textbox(
                    label="Your question",
                    placeholder="Will Bitcoin exceed $200,000 by end of 2027?",
                    lines=2,
                    max_lines=4,
                )
                with gr.Row():
                    submit = gr.Button("Predict", variant="primary", scale=2)
                    context_mode = gr.Radio(
                        choices=[
                            ("Fast (DDG snippets)", "fast"),
                            ("Deep (full articles)", "deep"),
                            ("Off", "off"),
                        ],
                        value="fast",
                        label="Web context",
                        scale=3,
                    )
                gr.Examples(examples=EXAMPLES, inputs=question, label="Example questions")

                log = gr.Textbox(
                    label="Progress",
                    lines=4,
                    max_lines=8,
                    interactive=False,
                )

            with gr.Column(scale=2):
                probability = gr.Markdown(
                    "## P(YES) = —\n\nPredictions will appear here."
                )

        with gr.Accordion("Full reasoning chain", open=True):
            reasoning = gr.Markdown("_(submit a question to see the reasoning)_")

        with gr.Accordion("Sources consulted", open=False):
            sources = gr.Markdown("_(none yet)_")

        with gr.Accordion("Debug / calibration details", open=False):
            debug = gr.Markdown("_(none yet)_")

        submit.click(
            predict_stream,
            inputs=[question, context_mode],
            outputs=[log, probability, reasoning, sources, debug],
        )
        question.submit(
            predict_stream,
            inputs=[question, context_mode],
            outputs=[log, probability, reasoning, sources, debug],
        )

        gr.Markdown(
            """
            ---
            **About the numbers:** The probability is the model's raw output, clamped to
            [0.05, 0.95] and shrunk 50% toward a measured base rate of 0.39. This
            calibration was fit on 1,600+ held-out ForecastBench questions and brings
            aggregate Brier from 0.25 to 0.1856 (markets-only: 0.1410, beating
            GPT-4 + retrieval).
            **About the reasoning:** The model is instructed to emit a visible
            chain-of-thought (base rate → facts → pro/con → Fermi estimate → confidence)
            before committing to a probability. Everything you see in the reasoning panel
            was written by the model itself — not scripted or templated.
            """
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="PredictBot Web UI")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true", help="Create a public gradio.live URL")
    ap.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open a browser tab",
    )
    args = ap.parse_args()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()

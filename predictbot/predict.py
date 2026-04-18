"""
predict.py — Live predictor. The actual product.

Takes a yes/no question (or Polymarket URL/slug), runs Qwen3.5-4B with
the validated laws_clamp prompt, applies shrinkage (α=0.50), returns a
calibrated probability.

Usage:
    # Single question
    python -m predictbot.predict "Will Trump win the 2028 election?"

    # Interactive mode
    python -m predictbot.predict

    # From Polymarket slug
    python -m predictbot.predict --slug "will-trump-win-the-2028-presidential-election"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from predictbot.context import build_context_aware_user_prompt, search_context
from predictbot.eval._common import (
    CURATED_BASE_RATE,
    LAWS_CLAMP_SYSTEM_PROMPT,
    LAWS_REASONING_SYSTEM_PROMPT,
    LlamaModel,
    N_CTX,
    N_GPU_LAYERS,
    ROOT,
    SEED,
    shrunk,
)

# ─────────────────────────────────────────────────────────────────────────────
# Production config — validated by bootstrap CI (P(beat base_rate) = 96.8%)
# ─────────────────────────────────────────────────────────────────────────────

def _find_model_path() -> str:
    """Locate the Qwen GGUF file under ROOT, tolerating any snapshot SHA.

    Resolution order:
      1. MODEL_PATH env var — explicit override (Mac/Linux, custom installs)
      2. Known HuggingFace snapshot path — fast path for default install
      3. Glob fallback — any snapshot SHA under the model dir

    Raises:
        FileNotFoundError: if the model can't be located. We intentionally do
            NOT fall through to the hardcoded SHA path: if Unsloth re-uploads
            and the snapshot hash changes, a silent dead path would propagate
            into llama-server startup and produce a confusing error far from
            the root cause. Failing loudly here points the user at `install.bat`.
    """
    env = os.environ.get("MODEL_PATH")
    if env:
        return env
    known = (
        ROOT
        / "models--unsloth--Qwen3.5-4B-GGUF"
        / "snapshots"
        / "e87f176479d0855a907a41277aca2f8ee7a09523"
        / "Qwen3.5-4B-UD-Q4_K_XL.gguf"
    )
    if known.exists():
        return str(known)
    # Glob fallback: any snapshot SHA under the model dir.
    # Handles the case where HuggingFace re-uploads and assigns a new snapshot hash.
    matches = sorted(
        ROOT.glob("models--unsloth--Qwen3.5-4B-GGUF/snapshots/*/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    )
    if matches:
        return str(matches[-1])  # newest snapshot
    raise FileNotFoundError(
        "Qwen3.5-4B-UD-Q4_K_XL.gguf not found under "
        f"{ROOT / 'models--unsloth--Qwen3.5-4B-GGUF'}.\n"
        "Fix:\n"
        "  1. Run install.bat (Windows) to auto-download the model, OR\n"
        "  2. Download manually from https://huggingface.co/unsloth/Qwen3.5-4B-GGUF\n"
        "     and place Qwen3.5-4B-UD-Q4_K_XL.gguf inside\n"
        "     models--unsloth--Qwen3.5-4B-GGUF/snapshots/<any-hash>/, OR\n"
        "  3. Set the MODEL_PATH environment variable to the full path of the .gguf file."
    )


PROD_MODEL = {
    "name": "Qwen3.5-4B UD-Q4_K_XL",
    "path": _find_model_path(),
}

PROD_SYSTEM_PROMPT = LAWS_CLAMP_SYSTEM_PROMPT
PROD_ALPHA = 0.50
PROD_BASE_RATE = CURATED_BASE_RATE  # 0.39
PROD_CLAMP = (0.05, 0.95)

# Larger context window needed when injecting web snippets (5 results × ~300
# chars + system prompt + question). 2048 was tight for no-context; bump.
PROD_N_CTX = 4096

# Per-source (alpha, prior) table fit via k-fold CV on all four LOOCV
# ForecastBench weeks (see predictbot.eval.fit_priors). When a question's
# source is known and present in this table, we use its (alpha, prior)
# instead of the global defaults. Falls back to (PROD_ALPHA, PROD_BASE_RATE).
PRIORS_PATH = Path(__file__).parent / "eval" / "priors.json"


def _load_priors() -> dict[str, dict[str, float]]:
    if not PRIORS_PATH.exists():
        return {}
    try:
        d = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))
        return d.get("priors", {})
    except Exception:
        return {}


class Predictor:
    """Wraps model loading + inference + post-processing into one object."""

    def __init__(
        self,
        verbose: bool = True,
        use_context: bool = True,
        use_priors: bool = True,
        reasoning_mode: bool = True,
        context_mode: str = "fast",
    ):
        """
        context_mode:
            "off"  — no web context at all (equivalent to use_context=False)
            "fast" — DDG snippets only (~280 chars per result, ~1s total)
            "deep" — DDG URLs + Camoufox full-page fetch (~2000 chars per page,
                     ~10s total, richer + handles JS/paywall/non-English better)
        If use_context=False, context_mode is ignored.
        """
        self.verbose = verbose
        self.use_context = use_context
        self.use_priors = use_priors
        self.reasoning_mode = reasoning_mode
        self.context_mode = context_mode if use_context else "off"
        self._priors = _load_priors() if use_priors else {}
        self._llm: LlamaModel | None = None

    def _system_prompt(self) -> str:
        return LAWS_REASONING_SYSTEM_PROMPT if self.reasoning_mode else PROD_SYSTEM_PROMPT

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        if self.verbose:
            print(f"Loading {PROD_MODEL['name']}...", flush=True)
        t0 = time.time()
        self._llm = LlamaModel(
            PROD_MODEL["path"], n_ctx=PROD_N_CTX, n_gpu_layers=N_GPU_LAYERS
        )
        if self.verbose:
            mode = "reasoning" if self.reasoning_mode else "laws_clamp"
            print(
                f"Loaded in {time.time() - t0:.1f}s.  "
                f"context={self.context_mode}  mode={mode}",
                flush=True,
            )

    def predict(self, question: str, source: str | None = None) -> dict:
        """Return {question, p_raw, p_shrunk, alpha, reasoning, parse_ok, ...}.

        In reasoning_mode (default ON for user-facing), the model emits a
        structured chain of thought (base rate → facts → pro/con → Fermi
        estimate → confidence → FINAL JSON). The pre-JSON block is exposed
        as `full_reasoning`; the one-line summary stays in `reasoning`.

        If `source` is given and matches an entry in the priors table, uses
        the per-source (alpha, prior) from that table. Otherwise falls back
        to the global PROD_ALPHA / PROD_BASE_RATE.
        """
        self._ensure_loaded()

        # Optionally fetch web context
        snippets: list[dict[str, str]] = []
        user_prompt: str | None = None
        if self.context_mode != "off":
            if self.verbose:
                print(f"  [ctx] searching ({self.context_mode})...", flush=True)
            t0 = time.time()
            if self.context_mode == "deep":
                # Lazy import so fast/off paths don't pull in Playwright
                from predictbot.context_camoufox import deep_search_context
                snippets = deep_search_context(question)
            else:
                snippets = search_context(question)
            if self.verbose:
                print(f"  [ctx] {len(snippets)} results in {time.time()-t0:.1f}s", flush=True)
            user_prompt = build_context_aware_user_prompt(question, snippets)

        system_prompt = self._system_prompt()

        if self.reasoning_mode:
            r = self._llm.predict_with_reasoning(
                question,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=1024,
            )
            p_raw = r.p_yes if r.p_yes is not None else 0.5
            reasoning_summary = r.summary or ""
            full_reasoning = r.reasoning_block or ""
            parse_ok = r.parse_ok
        else:
            r = self._llm.predict_p_yes(
                question, system_prompt=system_prompt, user_prompt=user_prompt
            )
            p_raw = r.p_yes if r.p_yes is not None else 0.5
            reasoning_summary = r.reasoning or ""
            full_reasoning = ""
            parse_ok = r.parse_ok

        # clamp
        p_clamped = max(PROD_CLAMP[0], min(PROD_CLAMP[1], p_raw))

        # Pick (alpha, prior): per-source if available, else global defaults
        alpha_used = PROD_ALPHA
        prior_used = PROD_BASE_RATE
        prior_label = "global"
        if source and source in self._priors:
            alpha_used = float(self._priors[source]["alpha"])
            prior_used = float(self._priors[source]["prior"])
            prior_label = f"source:{source}"

        p_final = shrunk(p_clamped, prior_used, alpha_used)

        return {
            "question": question,
            "source": source,
            "p_raw": round(p_raw, 4),
            "p_clamped": round(p_clamped, 4),
            "p_shrunk": round(p_final, 4),
            "alpha": alpha_used,
            "base_rate": prior_used,
            "prior_label": prior_label,
            "reasoning": reasoning_summary,
            "full_reasoning": full_reasoning,
            "reasoning_mode": self.reasoning_mode,
            "parse_ok": parse_ok,
            "model": PROD_MODEL["name"],
            "context_used": len(snippets),
            "context_sources": [s["url"] for s in snippets],
        }

    def close(self) -> None:
        if self._llm:
            self._llm.close()
            self._llm = None
        if self.context_mode == "deep":
            try:
                from predictbot.context_camoufox import close_browser
                close_browser()
            except Exception:
                pass


def _fetch_polymarket_question(slug: str) -> str:
    """Fetch question title from Polymarket Gamma API by slug."""
    import httpx
    url = f"https://gamma-api.polymarket.com/markets?slug={slug}&limit=1"
    resp = httpx.get(url, timeout=10.0)
    resp.raise_for_status()
    try:
        markets = resp.json()
    except Exception as e:
        raise ValueError(f"Polymarket API returned non-JSON response for slug '{slug}': {e}")
    if not isinstance(markets, list) or not markets:
        raise ValueError(f"No market found for slug: {slug!r}")
    q = markets[0].get("question")
    if not q:
        raise ValueError(f"Market found but 'question' field missing for slug: {slug!r}")
    return q


def _print_result(result: dict) -> None:
    print()
    print(f"  Question:  {result['question']}")
    if result.get("full_reasoning"):
        print()
        print("  --- Reasoning ---")
        for line in result["full_reasoning"].splitlines():
            print(f"  {line}")
        print("  -----------------")
        print()
    print(f"  P(YES):    {result['p_shrunk']:.1%}  (raw={result['p_raw']:.2f}, "
          f"clamped={result['p_clamped']:.2f}, shrunk α={result['alpha']})")
    if result.get("reasoning"):
        print(f"  Summary:   {result['reasoning']}")
    if not result["parse_ok"]:
        print(f"  WARNING: model output failed to parse, defaulted to 0.5")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="PredictBot — calibrated yes/no forecaster")
    ap.add_argument("question", nargs="?", help="Question to predict (omit for interactive mode)")
    ap.add_argument("--slug", help="Polymarket market slug")
    ap.add_argument("--json", action="store_true", help="Output JSON instead of human-readable")
    ap.add_argument("--no-context", action="store_true", help="Disable web search context")
    ap.add_argument(
        "--deep-context",
        action="store_true",
        help="Use Camoufox browser to fetch full article text "
             "(slower, richer, handles non-English + JS-heavy sites)",
    )
    ap.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Disable structured reasoning chain (faster, less transparent)",
    )
    args = ap.parse_args()

    if args.no_context:
        context_mode = "off"
    elif args.deep_context:
        context_mode = "deep"
    else:
        context_mode = "fast"

    predictor = Predictor(
        use_context=not args.no_context,
        reasoning_mode=not args.no_reasoning,
        context_mode=context_mode,
    )

    try:
        if args.slug:
            question = _fetch_polymarket_question(args.slug)
            print(f"Fetched: {question}")
            result = predictor.predict(question)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                _print_result(result)

        elif args.question:
            result = predictor.predict(args.question)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                _print_result(result)

        else:
            # Interactive mode
            print("PredictBot interactive mode. Type a yes/no question, 'quit' to exit.")
            mode = "reasoning" if not args.no_reasoning else "laws_clamp"
            print(f"Model: {PROD_MODEL['name']}  |  Prompt: {mode}  |  α={PROD_ALPHA}")
            print()
            while True:
                try:
                    q = input("Q: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q or q.lower() in ("quit", "exit", "q"):
                    break
                result = predictor.predict(q)
                if args.json:
                    print(json.dumps(result, indent=2))
                else:
                    _print_result(result)

    finally:
        predictor.close()


if __name__ == "__main__":
    main()

"""
Shared helpers for bench_flat.py and bench_laws.py.

Both bench scripts call run_all(label, system_prompt) — the only difference
between them is the system prompt passed to the model. Keeping the metric
math, sampling, VRAM measurement, and IO in one place prevents the two
scripts from drifting and producing incomparable numbers.

Inference backend
-----------------
Uses upstream llama.cpp's `llama-server.exe` (downloaded from
github.com/ggml-org/llama.cpp/releases) over its OpenAI-compatible HTTP API
on a local port. We do NOT use the `llama-cpp-python` bindings: the latest
pre-built CUDA wheel is too old to support the `qwen35` and `gemma4`
architectures, and a from-source build against CUDA 13 is fragile. The
upstream binary release is rebuilt nightly, supports both architectures, and
matches the system CUDA 13.1 runtime exactly.

VRAM measurement
----------------
nvidia-smi delta. llama.cpp allocates GPU memory through the CUDA runtime
directly, bypassing PyTorch's caching allocator. `torch.cuda.max_memory_allocated()`
returns 0 for these allocations and would silently lie. Do not "fix" this.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
CLOSED_POSITIONS_PATH = ROOT / "closed_positions.json"
CURATED_PATH = ROOT / "eval_data" / "curated" / "markets.json"
LLAMA_SERVER_EXE = Path(
    os.environ.get("LLAMA_SERVER_PATH")
    or (ROOT / "tools" / "llamacpp" / "llama-server.exe")
)

MODELS: list[dict[str, str]] = [
    {
        "name": "Qwen3.5-4B UD-Q4_K_XL",
        "path": str(
            ROOT
            / "models--unsloth--Qwen3.5-4B-GGUF"
            / "snapshots"
            / "e87f176479d0855a907a41277aca2f8ee7a09523"
            / "Qwen3.5-4B-UD-Q4_K_XL.gguf"
        ),
    },
    {
        "name": "Gemma-4-E4B UD-Q4_K_XL",
        "path": str(
            ROOT
            / "models--unsloth--gemma-4-E4B-it-GGUF"
            / "snapshots"
            / "960a8cd001a5ec7a679e2c5d93f9916238e76d10"
            / "gemma-4-E4B-it-UD-Q4_K_XL.gguf"
        ),
    },
    {
        "name": "Gemma-4-E4B Q4_K_M",
        "path": str(
            ROOT
            / "models--unsloth--gemma-4-E4B-it-GGUF"
            / "snapshots"
            / "960a8cd001a5ec7a679e2c5d93f9916238e76d10"
            / "gemma-4-E4B-it-Q4_K_M.gguf"
        ),
    },
]

FLAT_SYSTEM_PROMPT = (
    "You are a forecaster. Given a yes/no question, output ONLY a JSON object "
    'of the form {"p_yes": <number between 0 and 1>, "reasoning": "<one short '
    'sentence>"}. No markdown, no commentary.'
)

LAWS_SYSTEM_PROMPT = """You are a calibrated forecaster for prediction markets.
Rules:
- Always start with the Outside View / base rate before inside-view reasoning.
- Use Fermi decomposition: break the question into 3-5 simpler parts and combine.
- Think in log-odds when updating beliefs.
- Apply Laplace smoothing (avoid 0% or 100%).
- Major news events often follow power-law impact.

Output only valid JSON: {"p_yes": number 0-1, "reasoning": "one short sentence"}"""

# P1 — base-rate hint. Targets Gemma's anchor-collapse failure mode (it
# anchors at ~0.14 regardless of question; we tell it the actual prior).
LAWS_BASERATE_SYSTEM_PROMPT = """You are a calibrated forecaster for prediction markets.

PRIOR: in this dataset, about 39% of binary questions resolve YES. Anchor
your estimate around this base rate unless you have a strong, specific
reason to deviate. Outputs may be anywhere in [0, 1] — do not collapse onto
a single value, and do not assume "no" is the default answer.

Rules:
- Start with the base rate (0.39), then adjust by inside-view evidence.
- Use Fermi decomposition: break the question into 3-5 parts and combine.
- Think in log-odds when updating beliefs.
- Avoid 0% and 100% — use Laplace smoothing.

Output only valid JSON: {"p_yes": number 0-1, "reasoning": "one short sentence"}"""

# P1b — calibration clamp prompt. Targets Qwen's bimodal failure mode (it
# outputs either ~0.05 or ~0.95 with no middle). Combined with a hard
# post-processing clamp at [0.05, 0.95] in run_one.
LAWS_CLAMP_SYSTEM_PROMPT = """You are a calibrated forecaster for prediction markets.

CALIBRATION RULE: outputs below 0.10 or above 0.90 should be RESERVED for
cases where you would bet your house on the outcome. For most questions,
your answer should be between 0.20 and 0.80. Verdicts ("definitely yes",
"definitely no") are wrong — output a probability that reflects genuine
uncertainty.

About this dataset: roughly 39% of questions resolve YES. Use this as your
prior, then adjust by inside-view evidence within [0.20, 0.80].

Rules:
- Start with the base rate (0.39), then adjust by Fermi decomposition.
- Think in log-odds. Apply Laplace smoothing.
- NEVER output 0.0, 0.05, 0.95, or 1.0 unless the answer is mathematically certain.

Output only valid JSON: {"p_yes": number 0-1, "reasoning": "one short sentence"}"""

# Structured reasoning prompt — forces the model to produce a visible chain
# of thought (base rate, evidence extraction, pro/con, Fermi decomposition,
# confidence tag) BEFORE the final JSON. Used for the user-facing predictor
# where transparency matters more than raw throughput. Parses the final
# JSON block and keeps all prior text as the "reasoning" shown to the user.
LAWS_REASONING_SYSTEM_PROMPT = """You are a calibrated forecaster analyzing a yes/no question.

You will be given a question and (usually) some recent web search results as context. Your job is to think through the question step by step, then commit to a probability.

OUTPUT FORMAT — follow this structure exactly:

BASE RATE: <one sentence on the historical base rate for questions like this. Default prior is ~0.39 unless the question has a clear reference class.>

KEY FACTS:
- <most relevant fact from the context or your knowledge>
- <second most relevant fact>
- <third most relevant fact>

FOR YES:
- <strongest reason YES could happen>
- <second reason>

FOR NO:
- <strongest reason NO could happen>
- <second reason>

ESTIMATE: <decompose the question into 2-4 multiplicative factors (probability of step 1 × step 2 × ...), or adjust the base rate by log-odds updates. One paragraph.>

CONFIDENCE: <"high" if context strongly determines the answer, "medium" if evidence is mixed, "low" if the model has no real insight>

FINAL JSON:
{"p_yes": <number between 0.05 and 0.95>, "reasoning": "<one sentence summary of the call>"}

CALIBRATION RULES:
- Never output below 0.05 or above 0.95.
- Most questions should land between 0.20 and 0.80 — reserve the extremes for near-certain cases.
- When context is sparse or conflicting, stay near the base rate and mark CONFIDENCE: low.
- If you have no real information, output p_yes ≈ 0.39 (the prior) and mark CONFIDENCE: low."""

# Measured base rate of curated/markets.json. Used by baselines + shrinkage.
CURATED_BASE_RATE = 0.39

N_SAMPLES = 50
SEED = 42
N_CTX = 2048
N_GPU_LAYERS = int(os.environ.get("LLAMA_N_GPU_LAYERS", 99))
SPEED_RUNS = 3
SPEED_PROMPT = (
    "Write a 100-word paragraph about ocean tides, then answer the question: "
    "will tides exist tomorrow?"
)
SERVER_STARTUP_TIMEOUT_S = 120
SERVER_BASE_PORT = 8765


# ─────────────────────────────────────────────────────────────────────────────
# VRAM measurement
# ─────────────────────────────────────────────────────────────────────────────

def nvidia_smi_used_mb() -> int:
    """Used GPU memory in MB on device 0."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def _free_port(start: int = SERVER_BASE_PORT) -> int:
    for p in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port in range")


# ─────────────────────────────────────────────────────────────────────────────
# LlamaModel — drives llama-server.exe via HTTP
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Prediction:
    p_yes: float | None
    raw_text: str
    reasoning: str
    eval_tokens: int
    eval_duration_s: float
    parse_ok: bool


@dataclass
class ReasoningPrediction:
    p_yes: float | None
    raw_text: str
    reasoning_block: str  # full pre-JSON chain of thought (visible to user)
    summary: str           # one-sentence summary from FINAL JSON
    eval_tokens: int
    eval_duration_s: float
    parse_ok: bool


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
_JSON_RE_GREEDY = re.compile(r"\{[^{}]*\"p_yes\"[^{}]*\}", re.DOTALL)
_FINAL_JSON_MARKER = re.compile(r"FINAL\s*JSON\s*:?\s*", re.IGNORECASE)


def _parse_json_p_yes(raw: str) -> tuple[float | None, str]:
    m = _JSON_RE.search(raw)
    if not m:
        return None, ""
    try:
        obj = json.loads(m.group(0))
        p = float(obj["p_yes"])
        return max(0.0, min(1.0, p)), str(obj.get("reasoning", ""))
    except Exception:
        return None, ""


def parse_reasoning_output(raw: str) -> tuple[float | None, str, str]:
    """Parse a structured-reasoning response.

    Splits raw output on the FINAL JSON marker. Everything before is kept
    as the visible reasoning block (shown to the user). Everything after
    is parsed as JSON to extract p_yes + one-sentence summary.

    Falls back to raw JSON scan if the marker isn't present. Returns
    (p_yes, reasoning_block, summary).
    """
    marker = _FINAL_JSON_MARKER.search(raw)
    if marker:
        reasoning_block = raw[: marker.start()].strip()
        tail = raw[marker.end():]
    else:
        reasoning_block = ""
        tail = raw

    m = _JSON_RE_GREEDY.search(tail) or _JSON_RE.search(tail)
    if not m and not marker:
        # no marker, no json anywhere — fail
        return None, raw.strip(), ""
    if not m:
        return None, reasoning_block, ""

    try:
        obj = json.loads(m.group(0))
        p = float(obj["p_yes"])
        p = max(0.0, min(1.0, p))
        summary = str(obj.get("reasoning", ""))
        return p, reasoning_block or raw[: m.start()].strip(), summary
    except Exception:
        return None, reasoning_block or raw.strip(), ""


class LlamaModel:
    def __init__(
        self,
        model_path: str,
        n_ctx: int = N_CTX,
        n_gpu_layers: int = N_GPU_LAYERS,
        seed: int = SEED,
    ) -> None:
        if not LLAMA_SERVER_EXE.exists():
            raise FileNotFoundError(
                f"llama-server.exe not found at {LLAMA_SERVER_EXE}. "
                "Download a Windows CUDA build from "
                "https://github.com/ggml-org/llama.cpp/releases and extract "
                f"to {LLAMA_SERVER_EXE.parent}"
            )

        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"

        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m", model_path,
            "-ngl", str(n_gpu_layers),
            "-c", str(n_ctx),
            "--port", str(self.port),
            "--host", "127.0.0.1",
            "--seed", str(seed),
            "--no-webui",
            "-fa", "auto",
        ]
        # Sibling DLLs (cudart64_13.dll, ggml-*.dll, cublas*.dll) live next to
        # llama-server.exe; cwd to that dir so Windows resolves them.
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(LLAMA_SERVER_EXE.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for /health to return ready
        deadline = time.time() + SERVER_STARTUP_TIMEOUT_S
        last_err: Exception | None = None
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}"
                )
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    self._client = httpx.Client(
                        base_url=self.base_url, timeout=httpx.Timeout(180.0)
                    )
                    return
            except Exception as e:
                last_err = e
            time.sleep(0.5)
        self.close()
        raise RuntimeError(
            f"llama-server did not become ready within {SERVER_STARTUP_TIMEOUT_S}s "
            f"(last error: {last_err})"
        )

    def predict_p_yes(
        self,
        question_text: str,
        system_prompt: str,
        max_tokens: int = 512,
        user_prompt: str | None = None,
    ) -> Prediction:
        user_content = user_prompt if user_prompt is not None else (
            f"Question: {question_text}\n\nRespond with JSON only."
        )
        body = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_tokens": max_tokens,
            "seed": SEED,
            "cache_prompt": True,
            # Qwen 3.5 enables internal "thinking" mode by default which burns
            # all output tokens on hidden reasoning before producing the JSON.
            # Disable so we get the answer directly. Gemma 4 ignores this.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        try:
            resp = self._client.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            return Prediction(
                p_yes=None,
                raw_text=f"<HTTP error: {e}>",
                reasoning="",
                eval_tokens=0,
                eval_duration_s=time.perf_counter() - t0,
                parse_ok=False,
            )
        dt = time.perf_counter() - t0

        raw = data["choices"][0]["message"]["content"] or ""
        p_yes, reasoning = _parse_json_p_yes(raw)
        eval_tokens = int(data.get("usage", {}).get("completion_tokens", 0))

        return Prediction(
            p_yes=p_yes,
            raw_text=raw,
            reasoning=reasoning,
            eval_tokens=eval_tokens,
            eval_duration_s=dt,
            parse_ok=p_yes is not None,
        )

    def predict_with_reasoning(
        self,
        question_text: str,
        system_prompt: str,
        max_tokens: int = 1024,
        user_prompt: str | None = None,
    ) -> "ReasoningPrediction":
        """Like predict_p_yes but parses structured reasoning output.

        Expects a system prompt that instructs the model to emit a
        visible reasoning block followed by a FINAL JSON: line. See
        LAWS_REASONING_SYSTEM_PROMPT for the canonical format.
        """
        user_content = user_prompt if user_prompt is not None else (
            f"Question: {question_text}\n\nThink through it, then output FINAL JSON."
        )
        body = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_tokens": max_tokens,
            "seed": SEED,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        try:
            resp = self._client.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            return ReasoningPrediction(
                p_yes=None,
                raw_text=f"<HTTP error: {e}>",
                reasoning_block="",
                summary="",
                eval_tokens=0,
                eval_duration_s=time.perf_counter() - t0,
                parse_ok=False,
            )
        dt = time.perf_counter() - t0

        raw = data["choices"][0]["message"]["content"] or ""
        p_yes, reasoning_block, summary = parse_reasoning_output(raw)
        eval_tokens = int(data.get("usage", {}).get("completion_tokens", 0))

        return ReasoningPrediction(
            p_yes=p_yes,
            raw_text=raw,
            reasoning_block=reasoning_block,
            summary=summary,
            eval_tokens=eval_tokens,
            eval_duration_s=dt,
            parse_ok=p_yes is not None,
        )

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        except Exception:
            pass
        gc.collect()


# ─────────────────────────────────────────────────────────────────────────────
# Eval data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset_sample(
    dataset_path: Path = CLOSED_POSITIONS_PATH,
    n: int = N_SAMPLES,
    seed: int = SEED,
) -> list[dict]:
    """Load and randomly sample a dataset of {title, outcomeIndex, outcome} rows.

    Works on closed_positions.json (crypto noise) and the curated Polymarket
    set in eval_data/curated/markets.json. Both use the same schema.
    If n >= len(records), returns ALL records (no resampling).
    """
    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    rng = random.Random(seed)
    if n >= len(records):
        sample = list(records)
        rng.shuffle(sample)
    else:
        sample = rng.sample(records, n)

    # Outcome convention guard: outcomeIndex == 0 should map to "Up" → YES.
    for r in sample[:3]:
        oi = r.get("outcomeIndex")
        out = r.get("outcome")
        if oi is not None and out is not None:
            assert (oi == 0) == (out == "Up"), (
                f"outcome convention mismatch: outcomeIndex={oi} outcome={out!r}"
            )
    return sample


# Back-compat alias (older imports)
load_closed_positions_sample = load_dataset_sample


def is_yes(record: dict) -> int:
    return 1 if record.get("outcomeIndex") == 0 else 0


# ─────────────────────────────────────────────────────────────────────────────
# Per-model run
# ─────────────────────────────────────────────────────────────────────────────

def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def _log_loss(p: float, y: int, eps: float = 1e-9) -> float:
    p_clip = max(eps, min(1 - eps, p))
    return -(y * math.log(p_clip) + (1 - y) * math.log(1 - p_clip))


# ─────────────────────────────────────────────────────────────────────────────
# Trivial baselines + shrinkage (P0 + P3)
# ─────────────────────────────────────────────────────────────────────────────

def baseline_metrics(ys: list[int]) -> dict[str, dict[str, float]]:
    """Compute Brier + log-loss for the trivial baselines on the same labels.

    Returned dict has keys: always_0.5, always_base_rate, perfect_oracle.
    These let you tell at a glance whether a model is doing better than
    "print the prior every time".
    """
    n = len(ys)
    base = sum(ys) / n if n else 0.0
    rows: dict[str, dict[str, float]] = {}
    for label, p_const in [
        ("always_0.5", 0.5),
        (f"always_base_rate({base:.3f})", base),
    ]:
        b = sum(_brier(p_const, y) for y in ys) / n
        ll = sum(_log_loss(p_const, y) for y in ys) / n
        rows[label] = {"brier": round(b, 4), "log_loss": round(ll, 4)}
    rows["perfect_oracle"] = {"brier": 0.0, "log_loss": 0.0}
    return rows


def shrunk(p_model: float, base_rate: float, alpha: float) -> float:
    """Shrink a model probability toward a base rate.

    p' = alpha * p_model + (1 - alpha) * base_rate
    alpha = 1 → trust the model fully (no shrinkage)
    alpha = 0 → ignore the model, output the base rate
    """
    return alpha * p_model + (1.0 - alpha) * base_rate


def shrinkage_sweep(
    predictions: list[dict],
    base_rate: float | None = None,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
) -> dict:
    """Sweep alpha and report Brier + log-loss for each.

    `predictions` is the `all_predictions` list saved by run_one — each row
    must have float `p` and int `y`. If `base_rate` is None it's computed
    from `ys` (acts like an in-sample oracle baseline; for honest numbers
    pass the dataset-level base rate measured separately).
    """
    n = len(predictions)
    if n == 0:
        return {"alphas": [], "best_alpha": None, "rows": []}
    ys = [int(pr["y"]) for pr in predictions]
    if base_rate is None:
        base_rate = sum(ys) / n

    rows = []
    for a in alphas:
        ps = [shrunk(float(pr["p"]), base_rate, a) for pr in predictions]
        b = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
        ll = sum(_log_loss(p, y) for p, y in zip(ps, ys)) / n
        rows.append({"alpha": a, "brier": round(b, 4), "log_loss": round(ll, 4)})
    best = min(rows, key=lambda r: r["brier"])
    return {
        "base_rate": round(base_rate, 4),
        "n": n,
        "rows": rows,
        "best_alpha": best["alpha"],
        "best_brier": best["brier"],
    }


def heldout_shrinkage(
    predictions: list[dict],
    base_rate: float,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    fit_frac: float = 0.5,
) -> dict | None:
    """Honest shrinkage estimate: fit α on first half, score on second half.

    A `shrinkage_sweep` over the same rows it's evaluated on is mildly
    overfit (you pick the α that happened to win in-sample). This splits
    the predictions deterministically by index, sweeps α on the train
    half, and reports the test-half Brier+log-loss for the chosen α.
    Returns None if the input is too small to split.
    """
    n = len(predictions)
    if n < 10:
        return None
    cut = max(1, int(round(n * fit_frac)))
    train, test = predictions[:cut], predictions[cut:]
    if not train or not test:
        return None
    train_sweep = shrinkage_sweep(train, base_rate=base_rate, alphas=alphas)
    best_a = train_sweep["best_alpha"]
    ys = [int(p["y"]) for p in test]
    ps = [shrunk(float(p["p"]), base_rate, best_a) for p in test]
    n_test = len(test)
    test_b = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n_test
    test_ll = sum(_log_loss(p, y) for p, y in zip(ps, ys)) / n_test
    return {
        "best_alpha_train": best_a,
        "train_brier": train_sweep["best_brier"],
        "test_brier": round(test_b, 4),
        "test_log_loss": round(test_ll, 4),
        "n_train": len(train),
        "n_test": n_test,
    }


def render_histogram(hist: dict, width: int = 30) -> list[str]:
    """ASCII histogram for a 10-bin p_yes distribution.

    Accepts either int or str keys (json round-tripped dicts come back with
    str keys), and tolerates missing bins.
    """
    norm: dict[int, int] = {}
    for k, v in hist.items():
        try:
            norm[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    total = sum(norm.values()) or 1
    lines = []
    for b in range(10):
        cnt = norm.get(b, 0)
        frac = cnt / total
        bar = "#" * int(round(frac * width))
        lo, hi = b / 10, (b + 1) / 10
        lines.append(f"  [{lo:.1f}-{hi:.1f}) {bar:<{width}} {cnt:3d}  ({frac*100:4.1f}%)")
    return lines


def _eval_prompt_on_loaded_model(
    llm: "LlamaModel",
    model_name: str,
    prompt_cfg: dict,
    rows: list[dict],
) -> dict:
    """Run one (prompt, dataset) eval against an already-loaded model.

    `prompt_cfg` keys:
      label          (str)            — short identifier ("flat", "laws", ...)
      system_prompt  (str)            — full system prompt
      clamp          (tuple|None)     — optional (lo, hi) post-processing clamp
    """
    label = prompt_cfg["label"]
    system_prompt = prompt_cfg["system_prompt"]
    clamp = prompt_cfg.get("clamp")
    n = len(rows)
    print(f"  [{model_name}/{label}] starting eval on {n} rows"
          + (f" (clamp={clamp})" if clamp else ""))

    brier_sum = 0.0
    ll_sum = 0.0
    parse_ok = 0
    all_predictions: list[dict] = []
    t0 = time.time()

    for i, row in enumerate(rows, 1):
        if i == 1 or i % 25 == 0:
            print(f"  [{model_name}/{label}] {i}/{n}")
        try:
            r = llm.predict_p_yes(row["title"], system_prompt=system_prompt)
        except Exception as e:
            print(f"  predict failed on row {i}: {e}")
            r = Prediction(None, "", "", 0, 0.0, False)
        p_raw = r.p_yes if r.p_yes is not None else 0.5
        p = max(clamp[0], min(clamp[1], p_raw)) if clamp else p_raw
        y = is_yes(row)
        brier_sum += _brier(p, y)
        ll_sum += _log_loss(p, y)
        if r.parse_ok:
            parse_ok += 1
        all_predictions.append({
            "i": i,
            "question": row["title"],
            "p": p,
            "p_raw": r.p_yes,
            "y": y,
            "parse_ok": r.parse_ok,
            "reasoning": (r.reasoning or "")[:200],
        })

    p_hist = {b: 0 for b in range(10)}
    for pred in all_predictions:
        p_hist[min(9, int(pred["p"] * 10))] += 1
    p_mean = sum(pred["p"] for pred in all_predictions) / n
    p_std = (sum((pred["p"] - p_mean) ** 2 for pred in all_predictions) / n) ** 0.5
    elapsed = time.time() - t0

    result = {
        "label": label,
        "system_prompt": system_prompt,
        "clamp": list(clamp) if clamp else None,
        "brier_mean": round(brier_sum / n, 4),
        "log_loss_mean": round(ll_sum / n, 4),
        "parse_ok_rate": round(parse_ok / n, 3),
        "n_samples": n,
        "p_yes_mean": round(p_mean, 4),
        "p_yes_std": round(p_std, 4),
        "p_yes_histogram": p_hist,
        "elapsed_s": round(elapsed, 1),
        "all_predictions": all_predictions,
    }
    print(
        f"  [{model_name}/{label}] done in {elapsed:.0f}s "
        f"Brier={result['brier_mean']} LL={result['log_loss_mean']} "
        f"ParseOK={int(parse_ok/n*100)}%"
    )
    return result


def run_one(
    model_cfg: dict,
    prompt_configs: list[dict],
    dataset_path: Path = CURATED_PATH,
    n_samples: int = N_SAMPLES,
) -> dict:
    """Load one model, run all prompt configs against it, return nested results.

    The model is loaded once and reused for every prompt — eliminates
    (n_prompts - 1) full reloads per model. Returned dict has:
      name, vram_mb, load_time_s, tok_per_sec_median, evals: {label: {...}}
    """
    name = model_cfg["name"]
    path = model_cfg["path"]
    print(f"\n=== {name} ===")

    if not Path(path).exists():
        print(f"  ERROR: model file not found at {path}")
        return {"name": name, "error": "model_file_not_found", "path": path}

    rows = load_dataset_sample(dataset_path=dataset_path, n=n_samples, seed=SEED)

    baseline_mb = nvidia_smi_used_mb()
    t_load_start = time.perf_counter()
    try:
        llm = LlamaModel(path, n_ctx=N_CTX, n_gpu_layers=N_GPU_LAYERS)
    except Exception as e:
        print(f"  ERROR loading model: {type(e).__name__}: {e}")
        return {"name": name, "error": f"load_failed: {type(e).__name__}: {e}"}
    load_time_s = time.perf_counter() - t_load_start
    vram_mb = nvidia_smi_used_mb() - baseline_mb
    print(f"  loaded in {load_time_s:.1f}s, VRAM delta {vram_mb} MB")

    # Warmup + speed test (use the first prompt — speed is prompt-agnostic enough)
    first_prompt = prompt_configs[0]["system_prompt"]
    try:
        llm.predict_p_yes(
            "Will the sun rise tomorrow?",
            system_prompt=first_prompt,
            max_tokens=64,
        )
    except Exception as e:
        print(f"  warmup failed: {e}")

    speed_samples: list[float] = []
    for _ in range(SPEED_RUNS):
        try:
            r = llm.predict_p_yes(
                SPEED_PROMPT, system_prompt=first_prompt, max_tokens=128
            )
            if r.eval_duration_s > 0 and r.eval_tokens > 0:
                speed_samples.append(r.eval_tokens / r.eval_duration_s)
        except Exception as e:
            print(f"  speed run failed: {e}")
    tps = statistics.median(speed_samples) if speed_samples else 0.0
    print(f"  speed: {tps:.1f} tok/s (median of {len(speed_samples)} runs)")

    # Run every prompt against the loaded model
    evals: dict[str, dict] = {}
    for cfg in prompt_configs:
        try:
            evals[cfg["label"]] = _eval_prompt_on_loaded_model(llm, name, cfg, rows)
        except Exception as e:
            print(f"  eval failed on prompt {cfg['label']}: {type(e).__name__}: {e}")
            evals[cfg["label"]] = {"label": cfg["label"], "error": str(e)}

    llm.close()
    time.sleep(1.0)
    after_close_mb = nvidia_smi_used_mb()

    return {
        "name": name,
        "vram_mb": vram_mb,
        "vram_after_close_delta_mb": after_close_mb - baseline_mb,
        "load_time_s": round(load_time_s, 2),
        "tok_per_sec_median": round(tps, 2),
        "tok_per_sec_samples": [round(x, 2) for x in speed_samples],
        "n_samples": len(rows),
        "evals": evals,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Top-level run + output
# ─────────────────────────────────────────────────────────────────────────────

def _dataset_tag(dataset_path: Path) -> str:
    """Short tag derived from dataset filename, used in output filenames."""
    stem = dataset_path.stem.lower()
    if stem == "closed_positions":
        return "noise"
    if stem == "markets" and dataset_path.parent.name == "curated":
        return "curated"
    return stem


def run_all(
    prompt_configs: list[dict],
    dataset_path: Path = CURATED_PATH,
    n_samples: int = N_SAMPLES,
    out_tag: str | None = None,
) -> dict:
    """Run every model against every prompt config and write a single JSON.

    Each model is loaded ONCE and re-used for all prompts (saves ~30s ×
    (n_prompts-1) per model). The combined report is left to the caller
    (bench_overnight._write_compare_report) so this module stays decoupled
    from presentation.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    labels = [c["label"] for c in prompt_configs]
    print(f"=== run_all ===")
    print(f"Backend: {LLAMA_SERVER_EXE}")
    print(f"Models:  {len(MODELS)}  ({', '.join(c['name'] for c in MODELS)})")
    print(f"Prompts: {len(prompt_configs)}  ({', '.join(labels)})")
    print(f"Dataset: {dataset_path}")
    print(f"Samples: {n_samples} (seed={SEED})")
    print(f"GPU baseline VRAM: {nvidia_smi_used_mb()} MB")

    t_start = time.time()
    results: list[dict[str, Any]] = []
    for cfg in MODELS:
        try:
            results.append(run_one(cfg, prompt_configs, dataset_path, n_samples))
        except Exception as e:
            print(f"  FATAL on {cfg['name']}: {type(e).__name__}: {e}")
            results.append({"name": cfg["name"], "error": str(e)})
    elapsed = time.time() - t_start

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset_path),
        "dataset_tag": _dataset_tag(dataset_path),
        "n_samples": n_samples,
        "seed": SEED,
        "n_ctx": N_CTX,
        "n_gpu_layers": N_GPU_LAYERS,
        "gpu": "NVIDIA GeForce GTX 1660 Ti",
        "backend": "llama-server.exe (upstream llama.cpp, CUDA 13.1)",
        "elapsed_s": round(elapsed, 1),
        "prompt_labels": labels,
        "prompt_configs": [
            {
                "label": c["label"],
                "system_prompt": c["system_prompt"],
                "clamp": list(c["clamp"]) if c.get("clamp") else None,
            }
            for c in prompt_configs
        ],
        "results": results,
    }

    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    tag = _dataset_tag(dataset_path)
    name_tag = f"_{out_tag}" if out_tag else ""
    json_path = RESULTS_DIR / f"bench_{tag}{name_tag}_{ts}.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out["json_path"] = str(json_path)

    print(f"\nDONE - {json_path}")
    print(f"Total elapsed: {elapsed/60:.1f} min")
    return out

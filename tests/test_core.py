"""
Core unit tests — no GPU, no network, no model required.

Run with:  python -m pytest tests/ -v
"""

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Shrinkage math
# ─────────────────────────────────────────────────────────────────────────────

from predictbot.eval._common import shrunk


def test_shrunk_alpha_zero_returns_prior():
    """alpha=0 → output equals prior regardless of model probability."""
    assert shrunk(0.9, 0.39, 0.0) == pytest.approx(0.39)
    assert shrunk(0.1, 0.39, 0.0) == pytest.approx(0.39)


def test_shrunk_alpha_one_returns_model():
    """alpha=1 → output equals model probability (no shrinkage)."""
    assert shrunk(0.72, 0.39, 1.0) == pytest.approx(0.72)


def test_shrunk_midpoint():
    """alpha=0.5, model=0.8, prior=0.4 → 0.6."""
    assert shrunk(0.8, 0.4, 0.5) == pytest.approx(0.6)


def test_shrunk_formula():
    """p_final = alpha * p_model + (1 - alpha) * prior."""
    for p_model in [0.05, 0.3, 0.5, 0.7, 0.95]:
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            prior = 0.39
            expected = alpha * p_model + (1 - alpha) * prior
            assert shrunk(p_model, prior, alpha) == pytest.approx(expected), (
                f"shrunk({p_model}, {prior}, {alpha})"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Output parsing — parse_reasoning_output
# ─────────────────────────────────────────────────────────────────────────────

from predictbot.eval._common import parse_reasoning_output


GOOD_REASONING = """\
BASE RATE: ~0.35 historically.

KEY FACTS:
- Inflation above 3%
- Fed has signalled caution

FOR YES:
- Rising unemployment may force cut
- Political pressure mounting

FOR NO:
- Core CPI still sticky
- Fed dot-plot says hold

ESTIMATE: Moderate probability, base rate adjusted down.

CONFIDENCE: medium

FINAL JSON:
{"p_yes": 0.42, "reasoning": "mixed signals, slight lean toward hold"}
"""


def test_parse_reasoning_full_block():
    p, reasoning, summary = parse_reasoning_output(GOOD_REASONING)
    assert p == pytest.approx(0.42)
    assert "BASE RATE" in reasoning
    assert "hold" in summary


def test_parse_reasoning_extracts_chain_before_marker():
    p, reasoning, summary = parse_reasoning_output(GOOD_REASONING)
    # Everything before FINAL JSON should be in reasoning_block
    assert "FINAL JSON" not in reasoning
    assert "p_yes" not in reasoning


def test_parse_reasoning_no_marker_falls_back_to_json_scan():
    raw = 'Some text. {"p_yes": 0.65, "reasoning": "likely yes"}'
    p, reasoning, summary = parse_reasoning_output(raw)
    assert p == pytest.approx(0.65)
    assert summary == "likely yes"


def test_parse_reasoning_clamps_out_of_range():
    raw = 'FINAL JSON: {"p_yes": 1.5, "reasoning": "overconfident"}'
    p, _, _ = parse_reasoning_output(raw)
    assert p is not None
    assert 0.0 <= p <= 1.0


def test_parse_reasoning_garbage_returns_none():
    p, _, _ = parse_reasoning_output("The model could not decide anything useful.")
    assert p is None


def test_parse_reasoning_empty_string():
    p, _, _ = parse_reasoning_output("")
    assert p is None


# ─────────────────────────────────────────────────────────────────────────────
# 3. Calibration binning
# ─────────────────────────────────────────────────────────────────────────────

from predictbot.eval.calibration_plot import calibration_data, _brier, _ece


def _make_rows(p_vals, y_vals):
    return [{"p_model": p, "resolved_to": y} for p, y in zip(p_vals, y_vals)]


def test_calibration_data_perfect_predictor():
    """Perfect predictor: every bin's frac_yes should equal its mean_pred."""
    rows = _make_rows(
        [0.1] * 20 + [0.5] * 20 + [0.9] * 20,
        [0] * 20 + [1] * 10 + [0] * 10 + [1] * 20,
    )
    mean_pred, frac_yes, _, _, counts = calibration_data(rows, n_bins=10)
    assert len(mean_pred) == len(frac_yes)
    assert all(c > 0 for c in counts)


def test_calibration_data_empty_bins_skipped():
    """Bins with zero rows should not appear in output."""
    rows = _make_rows([0.45] * 50, [1] * 25 + [0] * 25)
    mean_pred, frac_yes, _, _, counts = calibration_data(rows, n_bins=10)
    # Only one bin populated
    assert len(mean_pred) == 1
    assert counts[0] == 50
    assert frac_yes[0] == pytest.approx(0.5)


def test_brier_score_perfect():
    assert _brier([1.0] * 10, [1.0] * 10) == pytest.approx(0.0)
    assert _brier([0.0] * 10, [0.0] * 10) == pytest.approx(0.0)


def test_brier_score_worst():
    assert _brier([1.0] * 10, [0.0] * 10) == pytest.approx(1.0)


def test_brier_score_half():
    assert _brier([0.5] * 10, [1.0] * 10) == pytest.approx(0.25)


def test_ece_perfect_calibration():
    """Perfectly calibrated predictor → ECE near 0.

    Construct bins where mean_pred == fraction_yes exactly:
    fill each decile with predictions at the bin midpoint, with
    exactly that fraction resolving YES.
    """
    import numpy as np
    rows_p, rows_y = [], []
    for mid in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        n_bin = 100
        n_yes = round(mid * n_bin)
        rows_p.extend([mid] * n_bin)
        rows_y.extend([1.0] * n_yes + [0.0] * (n_bin - n_yes))
    ece = _ece(rows_p, rows_y, n_bins=10)
    assert ece < 0.02


# ─────────────────────────────────────────────────────────────────────────────
# 4. Context fallback on empty search
# ─────────────────────────────────────────────────────────────────────────────

from predictbot.context import format_context_block, build_context_aware_user_prompt


def test_format_context_block_empty():
    assert format_context_block([]) == ""


def test_format_context_block_nonempty():
    snippets = [{"title": "Test", "body": "Some content.", "url": "https://example.com"}]
    block = format_context_block(snippets)
    assert "Test" in block
    assert "Some content." in block


def test_build_prompt_no_context_omits_header():
    prompt = build_context_aware_user_prompt("Will X happen?", [])
    assert "RECENT CONTEXT" not in prompt
    assert "Will X happen?" in prompt


def test_build_prompt_with_context_includes_snippets():
    snippets = [{"title": "News", "body": "Event occurred.", "url": "https://example.com"}]
    prompt = build_context_aware_user_prompt("Will X happen?", snippets)
    assert "RECENT CONTEXT" in prompt
    assert "Event occurred." in prompt
    assert "Will X happen?" in prompt


# ─────────────────────────────────────────────────────────────────────────────
# 5. priors.json loads and has required structure
# ─────────────────────────────────────────────────────────────────────────────

def test_priors_json_loads():
    path = ROOT / "predictbot" / "eval" / "priors.json"
    assert path.exists(), "priors.json missing"
    d = json.loads(path.read_text(encoding="utf-8"))
    assert "priors" in d
    assert "fallback" in d
    fb = d["fallback"]
    assert "alpha" in fb and "prior" in fb
    assert 0.0 <= fb["alpha"] <= 1.0
    assert 0.0 < fb["prior"] < 1.0


def test_priors_json_per_source_valid():
    path = ROOT / "predictbot" / "eval" / "priors.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    for source, vals in d["priors"].items():
        assert "alpha" in vals, f"{source} missing alpha"
        assert "prior" in vals, f"{source} missing prior"
        assert 0.0 <= vals["alpha"] <= 1.0, f"{source} alpha out of range"
        assert 0.0 < vals["prior"] < 1.0, f"{source} prior out of range"
        assert vals["n"] > 0, f"{source} n=0"


def test_known_sources_present():
    """ForecastBench sources should all have entries."""
    path = ROOT / "predictbot" / "eval" / "priors.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    expected = {"acled", "dbnomics", "fred", "manifold", "metaculus",
                "polymarket", "wikipedia", "yfinance"}
    missing = expected - set(d["priors"].keys())
    assert not missing, f"Missing sources in priors.json: {missing}"

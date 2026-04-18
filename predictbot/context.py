"""
context.py — Web search context retrieval for prediction questions.

Fetches relevant recent snippets from DuckDuckGo, formats them for
injection into the prediction prompt. Makes the model act on real
information instead of guessing from priors.
"""

from __future__ import annotations

import re
import time
from typing import Any

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None  # type: ignore


MAX_RESULTS = 5
MAX_SNIPPET_CHARS = 280  # per result
SEARCH_TIMEOUT_S = 12.0
# "y" = past year. Use None for all-time (better for historical/long-horizon questions).
# Configurable via env var: DDG_TIMELIMIT=y|m|w|d|None
_DEFAULT_TIMELIMIT = "y"


def _strip(text: str) -> str:
    """Collapse whitespace, strip HTML-ish junk."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def search_context(
    question: str,
    max_results: int = MAX_RESULTS,
    max_chars: int = MAX_SNIPPET_CHARS,
    timelimit: str | None = None,
) -> list[dict[str, str]]:
    """Return list of {title, body, url} dicts for a question.

    Returns empty list on error — caller must handle no-context case.

    timelimit: DDG time filter ("y"=year, "m"=month, "w"=week, "d"=day, None=all).
    Defaults to DDG_TIMELIMIT env var, then "y". Pass None explicitly for
    historical or long-horizon questions where recency filtering hurts recall.
    """
    if DDGS is None:
        return []
    import os
    if timelimit is None:
        env_val = os.environ.get("DDG_TIMELIMIT", _DEFAULT_TIMELIMIT)
        timelimit = None if env_val.lower() in ("none", "") else env_val
    try:
        results = list(DDGS().text(question, max_results=max_results, timelimit=timelimit))
    except Exception as e:
        print(f"  [context] search failed: {e}")
        return []

    rows: list[dict[str, str]] = []
    for r in results[:max_results]:
        title = _strip(r.get("title", ""))
        body = _strip(r.get("body", ""))[:max_chars]
        url = r.get("href", "") or r.get("url", "")
        if not body:
            continue
        rows.append({"title": title, "body": body, "url": url})
    return rows


def format_context_block(snippets: list[dict[str, str]]) -> str:
    """Render snippets into a text block for prompt injection.

    Returns empty string if no snippets.
    """
    if not snippets:
        return ""
    lines = ["RECENT CONTEXT (from web search — may be incomplete or outdated):"]
    for i, s in enumerate(snippets, 1):
        lines.append(f"[{i}] {s['title']}")
        lines.append(f"    {s['body']}")
    return "\n".join(lines)


def build_context_aware_user_prompt(question: str, snippets: list[dict[str, str]]) -> str:
    """Assemble the user-message content with context + question."""
    ctx = format_context_block(snippets)
    if not ctx:
        return f"Question: {question}\n\nRespond with JSON only."
    return (
        f"{ctx}\n\n"
        f"Question: {question}\n\n"
        f"Use the context above where relevant, but treat it as potentially "
        f"incomplete — combine with the base rate and your own reasoning. "
        f"Respond with JSON only."
    )


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Will Bitcoin reach 200k by end of 2026?"
    print(f"Query: {q}\n")
    t0 = time.time()
    snippets = search_context(q)
    print(f"Got {len(snippets)} results in {time.time() - t0:.1f}s\n")
    print(format_context_block(snippets))

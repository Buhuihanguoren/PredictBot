"""
context_camoufox.py — Deep-context retrieval using Camoufox (stealth Firefox).

DDG-based `context.py` fetches 280-char snippets; this module uses the
same DDG search to get URLs, then spins up a real (stealthy) Firefox via
Camoufox to pull the full article text from each URL. The model then gets
1500-3000 chars per page × 3 pages of actual content, not teaser
summaries.

Tradeoffs vs fast DDG path:
    + much richer content, better handling of JS-heavy + non-English sites
    + bypasses most bot-detection + Cloudflare challenges
    - +5-10s latency per question (Firefox launch + 3 page fetches)
    - +~300 MB RAM while browser alive
    - requires `python -m camoufox fetch` once after pip install

Browser is kept alive across calls within one Predictor session via a
module-level singleton, so the ~3s launch cost is paid once per run, not
per question.

Usage:
    from predictbot.context_camoufox import deep_search_context
    snippets = deep_search_context("your question here", n_pages=3)
    # → list of {title, body, url} with body ~2000 chars
"""

from __future__ import annotations

import atexit
import re
import threading
import time
from typing import Any

try:
    from camoufox.sync_api import Camoufox
except ImportError:
    Camoufox = None  # type: ignore

try:
    from selectolax.parser import HTMLParser
except ImportError:
    HTMLParser = None  # type: ignore

from predictbot.context import search_context as _ddg_search

MAX_BODY_CHARS = 2000       # chars kept per page after extraction
PAGE_TIMEOUT_MS = 15_000    # navigation timeout per URL
PAGE_WAIT_MS = 2_000        # extra wait for dynamic content
DEFAULT_N_PAGES = 3         # how many URLs to actually fetch full text for


# ─────────────────────────────────────────────────────────────────────────────
# Browser singleton — one Camoufox process for the session, not per call
# ─────────────────────────────────────────────────────────────────────────────

_browser_lock = threading.Lock()
_browser_ctx: Any = None        # Camoufox() context manager instance
_browser: Any = None            # underlying Playwright browser
_browser_started = False


def _get_browser() -> Any:
    """Lazy-init + cache Camoufox browser. Returns the Playwright browser."""
    global _browser_ctx, _browser, _browser_started
    if _browser is not None:
        return _browser
    with _browser_lock:
        if _browser is not None:
            return _browser
        if Camoufox is None:
            raise RuntimeError(
                "Camoufox is not installed. Run:\n"
                "    pip install camoufox selectolax\n"
                "    python -m camoufox fetch"
            )
        # humanize=True adds subtle mouse + scroll to defeat behavioural bot-detect;
        # headless=True keeps it invisible for a UI.
        _browser_ctx = Camoufox(headless=True, humanize=True, i_know_what_im_doing=True)
        _browser = _browser_ctx.__enter__()
        _browser_started = True
        atexit.register(_shutdown)
        return _browser


def _shutdown() -> None:
    """Close browser at process exit."""
    global _browser_ctx, _browser, _browser_started
    if not _browser_started:
        return
    try:
        _browser_ctx.__exit__(None, None, None)
    except Exception:
        pass
    _browser = None
    _browser_ctx = None
    _browser_started = False


def close_browser() -> None:
    """Public close — for explicit cleanup."""
    _shutdown()


# ─────────────────────────────────────────────────────────────────────────────
# Text extraction
# ─────────────────────────────────────────────────────────────────────────────

_BLOCK_TAGS = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg"}


def _extract_readable_text(html: str, max_chars: int = MAX_BODY_CHARS) -> str:
    """Pull the main readable text out of a page HTML blob.

    Prefers <article> / <main>; falls back to <body>. Strips script/nav/etc.
    Collapses whitespace. Trims to max_chars at a word boundary.
    """
    if not html or HTMLParser is None:
        return ""
    tree = HTMLParser(html)

    # Remove junk nodes in place
    for tag in _BLOCK_TAGS:
        for node in tree.css(tag):
            node.decompose()

    container = tree.css_first("article") or tree.css_first("main") or tree.body
    if container is None:
        return ""

    text = container.text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    # Soft trim at a space to avoid mid-word cut
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > 0 else max_chars] + "…"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_page(page: Any, url: str) -> str:
    """Navigate + return the page HTML. Empty string on failure.

    If the failure looks like a dead browser/socket (laptop sleep, OOM,
    Playwright connection drop), kill the singleton so the next call
    gets a fresh Camoufox process instead of silently failing forever.
    """
    try:
        page.goto(url, timeout=PAGE_TIMEOUT_MS, wait_until="domcontentloaded")
        # Let the slowest async content settle briefly
        page.wait_for_timeout(PAGE_WAIT_MS)
        return page.content()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"  [camoufox] fetch failed {url}: {err}")
        # Detect transport-level failures (vs. per-page errors like 404/timeout)
        # and force browser respawn on next question.
        fatal_markers = (
            "TargetClosedError",
            "BrowserClosedError",
            "ConnectionClosed",
            "Target page, context or browser has been closed",
            "has been closed",
            "Connection closed",
        )
        if any(m in err for m in fatal_markers):
            print("  [camoufox] browser appears dead — closing singleton for respawn.")
            try:
                close_browser()
            except Exception:
                pass
        return ""


def deep_search_context(
    question: str,
    n_urls: int = 5,
    n_pages: int = DEFAULT_N_PAGES,
    max_chars: int = MAX_BODY_CHARS,
) -> list[dict[str, str]]:
    """DDG for URLs, Camoufox for full-text extraction.

    Returns list of {title, body, url} where body is ~max_chars of real
    article text (not a snippet). Empty list on total failure.

    First call launches Firefox (~3s). Subsequent calls reuse it.
    """
    ddg_rows = _ddg_search(question, max_results=n_urls)
    if not ddg_rows:
        return []

    try:
        browser = _get_browser()
    except Exception as e:
        err = str(e)
        hint = ""
        if "side-by-side" in err or "14001" in err or "spawn UNKNOWN" in err:
            hint = (
                "  [camoufox] Camoufox binary fails Windows SxS activation on this\n"
                "  system (upstream manifest bug — Firefox exe declares 'mozglue' as\n"
                "  a SxS assembly, but no such assembly is registered). Affects all\n"
                "  Camoufox versions as of 135.0.1-beta.24. Known workarounds:\n"
                "    - install VC++ 2015-2022 Runtime from\n"
                "      https://aka.ms/vs/17/release/vc_redist.x64.exe (may help some)\n"
                "    - open an issue at https://github.com/daijro/camoufox\n"
                "  Fast DDG mode works without Camoufox.\n"
            )
        elif "spawn" in err.lower() or "ENOENT" in err:
            hint = "  [camoufox] Binary missing. Run: python -m camoufox fetch\n"
        print(f"  [camoufox] browser init failed: {e}\n{hint}  Falling back to DDG snippets.")
        return ddg_rows

    # One page per call keeps state clean; could pool later if needed.
    context = browser.new_context()
    page = context.new_page()
    out: list[dict[str, str]] = []
    try:
        for row in ddg_rows[:n_pages]:
            url = row.get("url", "")
            if not url:
                continue
            t0 = time.time()
            html = _fetch_page(page, url)
            body = _extract_readable_text(html, max_chars=max_chars)
            if not body:
                # Fall back to DDG snippet so we don't drop the row
                body = row.get("body", "")
            if not body:
                continue
            out.append({
                "title": row.get("title", ""),
                "body": body,
                "url": url,
            })
            print(f"  [camoufox] {url}  ({len(body)} chars, {time.time()-t0:.1f}s)")
    finally:
        try:
            page.close()
            context.close()
        except Exception:
            pass

    return out


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Will Bitcoin reach 200k by end of 2026?"
    print(f"Query: {q}\n")
    t0 = time.time()
    snippets = deep_search_context(q, n_pages=3)
    print(f"\nGot {len(snippets)} pages in {time.time() - t0:.1f}s\n")
    for i, s in enumerate(snippets, 1):
        print(f"[{i}] {s['title']}")
        print(f"    {s['url']}")
        print(f"    {s['body'][:400]}...\n")
    close_browser()

"""
overnight_mega.py — run multiple ForecastBench weeks sequentially.

Invokes bench_forecastbench.main as subprocess calls so that a crash in one
week does not abort the remaining jobs. Each job writes its own log file
to results/_fb_mega_*.log. Designed for a sleep-length run (~8-9 hours on
a GTX 1660 Ti with context ON).

Job list (edit as needed):
  1. retro 2026-02-15   (~514 resolved rows, ~145 min)
  2. retro 2026-03-01   (~550 resolved rows, ~155 min)
  3. retro 2026-03-15   (~309 resolved rows, ~87 min)
  4. prospective 2026-04-12 (~500 questions, ~140 min)

The 2026-03-29 week is already benched (existing JSON will be reused for
multi-week prior fitting). Retro runs use --no-priors so the saved
p_clamped is clean for leave-one-week-out refit in post. The prospective
run uses priors (production config) since it is the locked claim.

Usage:
    python -m predictbot.eval.overnight_mega
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FB = ROOT / "eval_data" / "forecastbench"
LOGS = ROOT / "results"
LOGS.mkdir(parents=True, exist_ok=True)

PY = sys.executable

JOBS: list[tuple[str, list[str], str]] = [
    (
        "retro 2026-02-15",
        [
            PY, "-m", "predictbot.eval.bench_forecastbench",
            "--sources", "all", "--no-priors",
            "--questions", str(FB / "2026-02-15-llm.json"),
            "--resolutions", str(FB / "2026-02-15_resolution_set.json"),
        ],
        "_fb_mega_retro_2026-02-15.log",
    ),
    (
        "retro 2026-03-01",
        [
            PY, "-m", "predictbot.eval.bench_forecastbench",
            "--sources", "all", "--no-priors",
            "--questions", str(FB / "2026-03-01-llm.json"),
            "--resolutions", str(FB / "2026-03-01_resolution_set.json"),
        ],
        "_fb_mega_retro_2026-03-01.log",
    ),
    (
        "retro 2026-03-15",
        [
            PY, "-m", "predictbot.eval.bench_forecastbench",
            "--sources", "all", "--no-priors",
            "--questions", str(FB / "2026-03-15-llm.json"),
            "--resolutions", str(FB / "2026-03-15_resolution_set.json"),
        ],
        "_fb_mega_retro_2026-03-15.log",
    ),
    (
        "prospective 2026-04-12",
        [
            PY, "-m", "predictbot.eval.bench_forecastbench",
            "--prospective", "--sources", "all",
            "--questions", str(FB / "2026-04-12-llm.json"),
        ],
        "_fb_mega_prospective_2026-04-12.log",
    ),
]


def main() -> None:
    overall_log = LOGS / "_fb_mega_overall.log"
    overall_log.write_text(
        f"overnight_mega started {datetime.now().isoformat(timespec='seconds')}\n"
        f"{len(JOBS)} jobs queued\n",
        encoding="utf-8",
    )

    t_start = time.time()
    results: list[dict] = []
    for i, (label, cmd, logname) in enumerate(JOBS, 1):
        logpath = LOGS / logname
        header = (
            f"\n{'=' * 70}\n"
            f"[{i}/{len(JOBS)}] {label}\n"
            f"log: {logpath}\n"
            f"started: {datetime.now().isoformat(timespec='seconds')}\n"
            f"cmd: {' '.join(cmd)}\n"
            f"{'=' * 70}\n"
        )
        print(header, flush=True)
        with open(overall_log, "a", encoding="utf-8") as f:
            f.write(header)

        t0 = time.time()
        try:
            with open(logpath, "w", encoding="utf-8") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            rc = proc.returncode
        except Exception as e:
            rc = -1
            with open(logpath, "a", encoding="utf-8") as f:
                f.write(f"\n\nDRIVER EXCEPTION: {type(e).__name__}: {e}\n")
        dt = time.time() - t0

        line = (
            f"[{i}/{len(JOBS)}] {label}: exit={rc}  "
            f"elapsed={dt/60:.1f} min  log={logname}\n"
        )
        print(line, flush=True)
        with open(overall_log, "a", encoding="utf-8") as f:
            f.write(line)
        results.append({"label": label, "exit": rc, "elapsed_min": round(dt / 60, 1), "log": logname})

    total = time.time() - t_start
    footer = (
        f"\n{'=' * 70}\n"
        f"ALL DONE — total elapsed {total/60:.1f} min ({total/3600:.2f} hrs)\n"
        f"finished: {datetime.now().isoformat(timespec='seconds')}\n"
        f"{'=' * 70}\n"
    )
    for line in footer.splitlines():
        print(line, flush=True)
    with open(overall_log, "a", encoding="utf-8") as f:
        f.write(footer)
        for r in results:
            f.write(f"  {r['label']}: exit={r['exit']}  {r['elapsed_min']} min\n")


if __name__ == "__main__":
    main()

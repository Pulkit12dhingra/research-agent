"""
╔══════════════════════════════════════════════════════════════╗
║  CONCURRENCY PATTERN #3a — subprocess                       ║
╠══════════════════════════════════════════════════════════════╣
║  WHY HERE:                                                   ║
║  The analysis logic runs in a completely separate OS         ║
║  process (analysis_script.py). Key guarantees:              ║
║                                                              ║
║  ISOLATION   — a bug or crash in the script can't corrupt   ║
║                the orchestrator's state.                     ║
║  TIMEOUT     — asyncio.wait_for() enforces a hard deadline;  ║
║                proc.kill() terminates it if exceeded.        ║
║  SAFETY      — in production, LLM-generated code can be     ║
║                sandboxed here (resource limits, seccomp,     ║
║                restricted imports, etc.)                     ║
║                                                              ║
║  asyncio.create_subprocess_exec() is the async-friendly      ║
║  way to spawn processes — proc.communicate() is awaitable    ║
║  and doesn't block the event loop.                           ║
╚══════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import sys
from pathlib import Path

from core.config import config
from core.models import AnalysisReport, Article

# Path to the script that will run inside the subprocess
_SCRIPT_PATH = Path(__file__).parent / "analysis_script.py"


async def run_analysis(articles: list[Article]) -> AnalysisReport:
    """
    Serialize articles → spawn analysis_script.py → deserialize results.

    Communication:
        parent → child  :  JSON via stdin
        child  → parent :  JSON via stdout
    """
    if not articles:
        return AnalysisReport(
            article_count=0, by_source={}, avg_relevance=0.0,
            top_articles=[], top_keywords=[],
        )

    print(f"  [SUBPROC] analysis_agent → spawning subprocess "
          f"({len(articles)} articles)")

    # Serialize input data for the child process
    payload = json.dumps([a.to_dict() for a in articles]).encode()

    # Spawn the subprocess — does NOT block the event loop
    proc = await asyncio.create_subprocess_exec(
        sys.executable,           # same Python interpreter as the parent
        str(_SCRIPT_PATH),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        # Send data to stdin and wait for stdout — still non-blocking
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=payload),
            timeout=config.subprocess_timeout_seconds,
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        print(f"  [SUBPROC] analysis_agent → TIMEOUT after "
              f"{config.subprocess_timeout_seconds}s — process killed")
        return AnalysisReport(
            article_count=len(articles), by_source={},
            avg_relevance=0.0, top_articles=[], top_keywords=[],
        )

    if proc.returncode != 0:
        err = stderr.decode().strip()
        print(f"  [SUBPROC] analysis_agent → script error: {err}")
        return AnalysisReport(
            article_count=len(articles), by_source={},
            avg_relevance=0.0, top_articles=[], top_keywords=[],
        )

    # Parse the JSON output from the child process
    data = json.loads(stdout.decode())
    overall = data.get("overall", {})
    print(f"  [SUBPROC] analysis_agent → done "
          f"(avg relevance: {overall.get('avg_relevance', 0):.2f})")

    return AnalysisReport(
        article_count=overall.get("count", len(articles)),
        by_source={
            src: stats["count"]
            for src, stats in data.get("by_source", {}).items()
        },
        avg_relevance=overall.get("avg_relevance", 0.0),
        top_articles=data.get("top_articles", []),
        top_keywords=data.get("top_keywords", []),
    )

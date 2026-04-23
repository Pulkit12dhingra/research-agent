"""
Entry point — interactive CLI for the Research Agent.

Usage:
    python main.py                    # new session, random ID
    python main.py --session abc123   # resume an existing session
    python main.py --demo             # run a non-interactive 3-turn demo
"""

import argparse
import asyncio
import multiprocessing
import sys

# Must be set before any ProcessPoolExecutor is created.
# "fork" is faster on Linux/macOS; "spawn" is required on Windows.
if sys.platform != "win32":
    multiprocessing.set_start_method("fork", force=True)


async def _chat_loop(session_id: str | None) -> None:
    """Interactive multi-turn conversation loop."""
    import core.state as state_store
    from agents.threaded_memory.memory_agent import init_db
    from orchestrator.pipeline import ResearchPipeline

    # Initialise DB schema (runs once, fast)
    await init_db()

    pipeline = ResearchPipeline()
    state = state_store.get_or_create(session_id)

    print("\n" + "═" * 60)
    print("  Research Agent  (powered by Ollama + LangChain)")
    print(f"  Session: {state.session_id}")
    print("  Type your question, or 'quit' / Ctrl-C to exit.")
    print("═" * 60 + "\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting — bye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break

        answer = await pipeline.run(question, state)
        print(f"\nAssistant:\n{answer}\n")


async def _demo_run() -> None:
    """
    Non-interactive demo: fires 3 preset questions to show the full pipeline
    including token optimization on the 3rd turn.
    """
    import core.state as state_store
    from agents.threaded_memory.memory_agent import init_db
    from core.config import config
    from orchestrator.pipeline import ResearchPipeline

    # Lower threshold so token optimization triggers in the demo
    config.summarize_after_n_messages = 4

    await init_db()

    pipeline = ResearchPipeline()
    state = state_store.get_or_create("demo-session")

    questions = [
        "What is the transformer architecture in machine learning?",
        "How does attention mechanism work in transformers?",
        "What are the main differences between GPT and BERT?",
    ]

    for i, q in enumerate(questions, 1):
        print(f"\n{'#'*60}")
        print(f"  TURN {i}: {q}")
        print(f"{'#'*60}")
        answer = await pipeline.run(q, state)
        print(f"\nAssistant:\n{answer}\n")
        # Small pause so background tasks (DB sync, token opt) can run
        await asyncio.sleep(0.5)

    print("\n" + "═" * 60)
    print("  DEMO COMPLETE")
    print(f"  Total messages in state: {len(state.messages)}")
    print(f"  Rolling summary: {state.summary[:200] if state.summary else '(none yet)'}")
    print("═" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Research Agent CLI")
    parser.add_argument("--session", default=None, help="Resume a session by ID")
    parser.add_argument("--demo", action="store_true", help="Run non-interactive demo")
    args = parser.parse_args()

    if args.demo:
        asyncio.run(_demo_run())
    else:
        asyncio.run(_chat_loop(args.session))


if __name__ == "__main__":
    main()

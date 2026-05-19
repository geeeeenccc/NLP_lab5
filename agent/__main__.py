"""CLI: py -m agent "Your research question here" """

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

LAB5_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB5_ROOT))


def _model_label() -> str:
    from agent.llm import _use_ollama, resolve_llm_endpoint

    base, model, _ = resolve_llm_endpoint()
    if _use_ollama():
        return f"Ollama @ {base} ({model})"
    return f"{model} @ {base or '(set OPENAI_BASE_URL for vLLM)'}"


async def _print_interrupt_hint(app, config: dict) -> bool:
    snap = await app.aget_state(config)
    if snap.next:
        print("\n=== Human review required ===")
        print(f"Paused before: {snap.next}")
        print(f"Resume: py -m agent --resume --thread-id {config['configurable']['thread_id']}")
        return True
    return False


async def _invoke_question(app, config: dict, question: str) -> dict:
    return await app.ainvoke(
        {
            "research_question": question,
            "messages": [],
            "facts": [],
            "validated_ids": [],
            "tool_calls_count": 0,
            "validation_retry_count": 0,
            "phase": "plan",
        },
        config=config,
    )


async def _run_interactive(args: argparse.Namespace) -> int:
    from agent.config import MAX_GRAPH_STEPS
    from agent.graph import build_graph_async
    from agent.llm import is_llm_configured, llm_setup_hint
    from agent.trajectory import log_run

    if not is_llm_configured():
        print(llm_setup_hint(), file=sys.stderr)
        return 1

    app, _ = await build_graph_async()
    print(f"Model: {_model_label()}")
    print("Interactive mode — type any research question (Ukrainian/English).")
    print("Commands: empty line to skip, 'quit' to exit.\n")

    run_n = 0
    while True:
        try:
            question = input("Research> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        run_n += 1
        thread_id = f"{args.thread_id}-{run_n}"
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": MAX_GRAPH_STEPS,
        }
        print(f"\n--- run {run_n} (thread {thread_id}) ---\n")
        result = await _invoke_question(app, config, question)
        interrupted = await _print_interrupt_hint(app, config)
        log_run(thread_id, question, result if isinstance(result, dict) else dict(result), interrupted=interrupted)
        if not interrupted:
            print("\n=== Final answer ===\n")
            print(result.get("final_answer") or "(no answer)")
            print("\n=== Validated ids ===")
            print(result.get("validated_ids", []))
        print()

    return 0


async def _run_agent(args: argparse.Namespace) -> int:
    from agent.config import MAX_GRAPH_STEPS
    from agent.graph import build_graph_async
    from agent.llm import is_llm_configured, llm_setup_hint
    from agent.trajectory import log_run

    if not is_llm_configured():
        print(llm_setup_hint(), file=sys.stderr)
        return 1

    app, _ = await build_graph_async()
    config = {
        "configurable": {"thread_id": args.thread_id},
        "recursion_limit": MAX_GRAPH_STEPS,
    }

    if args.status:
        snap = await app.aget_state(config)
        print(f"thread_id: {args.thread_id}")
        print(f"next nodes: {snap.next}")
        vals = snap.values or {}
        print(f"phase: {vals.get('phase')}")
        print(f"tool_calls: {vals.get('tool_calls_count', 0)}")
        print(f"facts: {len(vals.get('facts', []))}")
        print(f"awaiting_human: {vals.get('awaiting_human')}")
        return 0

    if args.resume:
        print(f"Resuming thread: {args.thread_id}")
        result = await app.ainvoke(None, config=config)
        question = (await app.aget_state(config)).values.get("research_question", "")
    else:
        print(f"Model: {_model_label()}")
        print(f"Question: {args.question}\n")
        question = args.question
        result = await _invoke_question(app, config, question)

    interrupted = await _print_interrupt_hint(app, config)
    log_run(
        args.thread_id,
        question,
        result if isinstance(result, dict) else dict(result),
        interrupted=interrupted,
    )

    if not interrupted:
        print("\n=== Final answer ===\n")
        final = result.get("final_answer") if isinstance(result, dict) else None
        print(final or "(no answer)")
        print("\n=== Validated ids ===")
        print(result.get("validated_ids", []) if isinstance(result, dict) else [])

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Literature research agent — pass any free-form question "
            '(e.g. "find 5 most cited encoder-decoder papers from 2023").'
        )
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="",
        help="Natural-language research question (not a task id)",
    )
    parser.add_argument("--thread-id", default="cli-run-1")
    parser.add_argument("--list-tools", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue after human_review interrupt (same --thread-id)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show checkpoint state for --thread-id",
    )
    parser.add_argument("--no-fetch", action="store_true", help="Skip fetch MCP server")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print graph routing decisions (or set LAB5_DEBUG=1)",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Chat-style loop: type questions until quit (no fixed task menu)",
    )
    args = parser.parse_args()

    if args.no_fetch:
        os.environ["LAB5_MCP_FETCH"] = "0"
    if args.debug:
        os.environ["LAB5_DEBUG"] = "1"

    if args.list_tools:
        from agent.mcp_tools import load_mcp_tools_sync

        tools = load_mcp_tools_sync()
        print("MCP tools discovered:")
        for t in tools:
            desc = (t.description or "")[:80]
            print(f"  - {t.name}: {desc}...")
        return

    if args.interactive:
        raise SystemExit(asyncio.run(_run_interactive(args)))

    if not args.resume and not args.status and not args.question:
        parser.error(
            "Provide a free-form research question, --interactive, or use --list-tools / --status"
        )

    if not args.resume and not args.status:
        from agent.llm import is_llm_configured, llm_setup_hint

        if not is_llm_configured():
            print(llm_setup_hint(), file=sys.stderr)
            sys.exit(1)

    raise SystemExit(asyncio.run(_run_agent(args)))


if __name__ == "__main__":
    main()

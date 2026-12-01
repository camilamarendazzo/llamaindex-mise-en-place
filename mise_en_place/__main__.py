"""Command-line chat with the chef.

    python -m mise_en_place            # chat
    python -m mise_en_place --debug    # also print the shared state after each turn
    python -m mise_en_place --rebuild  # re-embed the recipes (after editing data/recipes)
"""

import argparse
import asyncio
import sys
import warnings

from llama_index.core.agent.workflow import AgentInput, ToolCallResult
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.workflow import Context

from mise_en_place.agents.build import build_chef

EXIT_WORDS = {"exit", "quit", "bye"}
# The 3B model occasionally returns an empty reply to small talk
FALLBACK_ANSWER = "Happy to help! Tell me which ingredients you have and I will find a recipe."

# The chat memory is passed explicitly every turn, so this warning is expected noise
warnings.filterwarnings("ignore", message=".*unserializable key: memory.*")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mise_en_place", description="Chat with the chef.")
    parser.add_argument("--debug", action="store_true", help="print the state after each turn")
    parser.add_argument("--rebuild", action="store_true", help="re-embed the recipe files")
    return parser.parse_args()


async def _run_turn(chef, ctx: Context, memory: ChatMemoryBuffer, message: str) -> str:
    """Run one user message, printing a live trace of agents and tools."""
    handler = chef.run(user_msg=message, ctx=ctx, memory=memory)
    async for event in handler.stream_events():
        if isinstance(event, AgentInput):
            print(f"  · {event.current_agent_name} is thinking...", flush=True)
        elif isinstance(event, ToolCallResult):
            print(f"  · {event.tool_name}({_short_args(event.tool_kwargs)})", flush=True)
    return str(await handler).strip() or FALLBACK_ANSWER


def _short_args(kwargs: dict) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in kwargs.items() if value)


async def chat(args: argparse.Namespace) -> None:
    print("Getting the kitchen ready...")
    chef = build_chef(rebuild_index=args.rebuild)
    # One Context and one memory for the whole session: this is what makes it a conversation
    ctx = Context(chef)
    memory = ChatMemoryBuffer.from_defaults()
    print("\nMise en Place - tell me what you have in your kitchen. Type 'exit' to leave.\n")

    while True:
        message = input("You: ").strip()
        if message.lower() in EXIT_WORDS:
            print("Chef: Enjoy your meal!")
            return
        if not message:
            continue
        try:
            answer = await _run_turn(chef, ctx, memory, message)
        except Exception as error:  # keep the session alive, e.g. if Ollama hiccups
            print(f"\n[error] {error}\nIs Ollama running? Try again.\n")
            continue
        print(f"\nChef: {answer}\n")
        if args.debug:
            print(f"  state: {await ctx.store.get('state')}\n")


def main() -> None:
    # Windows consoles default to cp1252, which cannot print every character the LLM writes
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        asyncio.run(chat(_parse_args()))
    except (KeyboardInterrupt, EOFError):
        print("\nChef: Bye!")


if __name__ == "__main__":
    main()

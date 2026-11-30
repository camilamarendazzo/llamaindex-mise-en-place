"""Run a sub-agent on behalf of the chef, sharing the chef's state.

Each sub-agent runs in its own Context, so it gets a fresh, focused memory with only
the chef's request. The shared state is copied in before the run and written back
after it, so the chef's Context stays the single source of truth across turns.
"""

from copy import deepcopy

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context, StopEvent

from mise_en_place.config import SUB_AGENT_MAX_ITERATIONS


async def run_sub_agent(agent: FunctionAgent, ctx: Context, request: str) -> str:
    """Run a sub-agent on a copy of the chef's state, then save the state it returns."""
    sub_ctx = Context(agent)
    await sub_ctx.store.set("state", deepcopy(await ctx.store.get("state")))

    handler = agent.run(
        user_msg=request,
        ctx=sub_ctx,
        max_iterations=SUB_AGENT_MAX_ITERATIONS,
        # On hitting the cap, write a final answer instead of raising an error
        early_stopping_method="generate",
    )
    # Forward the sub-agent's events, so callers streaming the chef also see them.
    # Skip its StopEvent: it would end the chef's own event stream early.
    async for event in handler.stream_events():
        if not isinstance(event, StopEvent):
            ctx.write_event_to_stream(event)
    response = await handler

    await ctx.store.set("state", await sub_ctx.store.get("state"))
    return str(response)

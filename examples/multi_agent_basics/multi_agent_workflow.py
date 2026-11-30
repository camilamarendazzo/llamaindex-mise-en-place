import asyncio

from llama_index.core.agent.workflow import AgentWorkflow, ReActAgent
from llama_index.core.workflow import Context
from llama_index.llms.ollama import Ollama

MODEL = "qwen2.5:3b"


async def add(ctx: Context, a: int, b: int) -> int:
    """Add two numbers."""
    # Count tool calls in the shared workflow state
    cur_state = await ctx.store.get("state")
    cur_state["num_fn_calls"] += 1
    await ctx.store.set("state", cur_state)
    return a + b


async def multiply(ctx: Context, a: int, b: int) -> int:
    """Multiply two numbers."""
    cur_state = await ctx.store.get("state")
    cur_state["num_fn_calls"] += 1
    await ctx.store.set("state", cur_state)
    return a * b


def build_workflow() -> AgentWorkflow:
    """Two agents that can hand off to each other and share a call counter."""
    # llm= expects an LLM object, not a model name string
    llm = Ollama(model=MODEL, request_timeout=120.0)

    # Functions can be passed directly: name and description come from the fn/docstring
    multiply_agent = ReActAgent(
        name="multiply_agent",
        description="Is able to multiply two integers",
        system_prompt="A helpful assistant that can use a tool to multiply numbers.",
        tools=[multiply],
        llm=llm,
    )
    addition_agent = ReActAgent(
        name="add_agent",
        description="Is able to add two integers",
        system_prompt="A helpful assistant that can use a tool to add numbers.",
        tools=[add],
        llm=llm,
    )
    return AgentWorkflow(
        agents=[multiply_agent, addition_agent],
        root_agent="multiply_agent",
        initial_state={"num_fn_calls": 0},
        state_prompt="Current state: {state}. User message: {msg}",
    )


async def main() -> None:
    workflow = build_workflow()
    ctx = Context(workflow)
    response = await workflow.run(user_msg="Can you add 5 and 3?", ctx=ctx)
    print(f"Response: {response}")

    # Inspect the shared state after the run
    state = await ctx.store.get("state")
    print(f"Tool calls: {state['num_fn_calls']}")


if __name__ == "__main__":
    asyncio.run(main())

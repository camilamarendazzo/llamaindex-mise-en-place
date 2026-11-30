import asyncio

from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context
from llama_index.llms.ollama import Ollama

from main import MODEL


def multiply(a: int, b: int) -> int:
    """Multiplies two integers and returns the resulting integer."""
    return a * b


async def run_agent() -> None:
    """Run a simple agent with a tool, keeping state across runs via Context."""
    # No keep_alive=0 here: the agent makes several LLM calls per run
    agent_llm = Ollama(model=MODEL, request_timeout=120.0)
    agent = AgentWorkflow.from_tools_or_functions(
        [FunctionTool.from_defaults(multiply)], llm=agent_llm
    )

    # The Context carries state across runs, but the chat memory is not
    # serializable and gets dropped between runs, so we pass it explicitly
    ctx = Context(agent)
    memory = ChatMemoryBuffer.from_defaults()
    for message in [
        "My name is Camilo, can you help me multiply 3 and 4?",
        "What was my name again?",
    ]:
        agent_response = await agent.run(user_msg=message, ctx=ctx, memory=memory)
        print(f"\nUser: {message}\nAgent: {agent_response}")


if __name__ == "__main__":
    asyncio.run(run_agent())

"""The chef orchestrator and its shopping sub-agent.

chef_agent is the entry point of every turn. It routes each user message to one
tool; the tools search and pick a recipe in code, run shopping_agent and update
the shared state, which becomes the answer.
"""

from copy import deepcopy

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.ollama import Ollama

from mise_en_place.agents.orchestration import run_sub_agent
from mise_en_place.agents.prompts import CHEF_PROMPT, SHOPPING_PROMPT
from mise_en_place.config import (
    LLM_CONTEXT_WINDOW,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)
from mise_en_place.domain.recipes import load_recipes
from mise_en_place.retrieval.index import build_retriever
from mise_en_place.tools.chef import make_chef_tools
from mise_en_place.tools.shopping import add_substitution, build_shopping_list
from mise_en_place.tools.state import INITIAL_STATE


def build_chef(rebuild_index: bool = False) -> FunctionAgent:
    """Create the shopping sub-agent and the chef that orchestrates it."""
    llm = Ollama(
        model=LLM_MODEL,
        request_timeout=LLM_TIMEOUT,
        temperature=LLM_TEMPERATURE,
        context_window=LLM_CONTEXT_WINDOW,
    )

    shopping_agent = FunctionAgent(
        name="shopping_agent",
        description="Builds the shopping list and suggests substitutions from the pantry.",
        system_prompt=SHOPPING_PROMPT,
        tools=[build_shopping_list, add_substitution],
        llm=llm,
    )

    # Dependency injection: the chef tools get this function instead of importing
    # the agent code, so tools/ never depends on agents/
    async def prepare_shopping(ctx: Context, request: str) -> str:
        return await run_sub_agent(shopping_agent, ctx, request)

    return FunctionAgent(
        name="chef_agent",
        description="Talks with the user and coordinates the meal planning.",
        system_prompt=CHEF_PROMPT,
        tools=make_chef_tools(build_retriever(rebuild_index), prepare_shopping, load_recipes()),
        llm=llm,
        # Deep copy, so runs never mutate the module-level template
        initial_state=deepcopy(INITIAL_STATE),
        # Send only the user's message: the tools read and report the state themselves.
        # (With the state injected, the 3B model echoed prompt text and replied empty.)
        state_prompt="{msg}",
        # Tools write to the shared state, so they must run one at a time
        allow_parallel_tool_calls=False,
    )

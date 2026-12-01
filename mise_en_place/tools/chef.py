"""Chef tools: one tool per user intent. The LLM routes, Python sequences.

A 3B model reliably picks one tool per message, but struggles to plan a chain of
calls, to pick the best search result and to report facts faithfully. So each tool
runs its steps in code (pantry, recipe search, shopping list), and with
return_direct=True its output, built from the state, is the final answer.
"""

from collections.abc import Awaitable, Callable

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import Context

from mise_en_place.domain.pantry import clean_items, has_ingredient
from mise_en_place.domain.recipes import Recipe, find_recipe
from mise_en_place.retrieval.search import find_candidates, pick_recipe
from mise_en_place.tools.state import format_plan, get_state, update_state

NO_RECIPE = "I could not find a recipe for that. Tell me more ingredients or what you feel like."

# Updates the shopping list in the state: (ctx, request) -> reply.
PrepareShopping = Callable[[Context, str], Awaitable[str]]


async def _change_pantry(ctx: Context, add: list[str], remove: list[str]) -> list[str]:
    state = await get_state(ctx)
    removed = clean_items(remove)
    pantry = [item for item in clean_items(state["pantry"] + add) if not has_ingredient(item, removed)]
    await update_state(ctx, pantry=pantry)
    return pantry


def make_chef_tools(
    retriever: BaseRetriever, prepare_shopping: PrepareShopping, recipes: dict[str, Recipe]
) -> list[FunctionTool]:
    """Build the chef's tools around the recipe search and the shopping step."""

    async def _choose_and_shop(ctx: Context, wishes: str, avoid: str | None = None) -> str:
        """Pick a recipe in code, then prepare its shopping list."""
        pantry = (await get_state(ctx))["pantry"]
        candidates = await find_candidates(retriever, recipes, pantry, wishes)
        recipe = pick_recipe(candidates, wishes, avoid)
        if recipe is None:
            return NO_RECIPE
        await update_state(ctx, recipe=recipe.name, recipe_ingredients=list(recipe.ingredients))
        await prepare_shopping(ctx, "Prepare the shopping list.")
        return format_plan(await get_state(ctx))

    async def plan_meal(ctx: Context, items: list[str], wishes: str = "") -> str:
        """Use when the user lists ingredients they have and wants a meal idea."""
        # Guard: the model sometimes calls this for greetings, with no ingredients
        if not clean_items(items):
            return "Tell me which ingredients you have and I will find you a recipe!"
        await _change_pantry(ctx, add=items, remove=[])
        return await _choose_and_shop(ctx, wishes)

    async def update_pantry(
        ctx: Context, add: list[str] | None = None, remove: list[str] | None = None
    ) -> str:
        """Use when the user says they also have, or do not have, some ingredients."""
        pantry = await _change_pantry(ctx, add=add or [], remove=remove or [])
        if not (await get_state(ctx))["recipe"]:
            return f"Pantry updated: {', '.join(pantry) or 'empty'}"
        await prepare_shopping(ctx, "Update the shopping list.")
        return format_plan(await get_state(ctx))

    async def change_recipe(ctx: Context, wishes: str = "") -> str:
        """Use when the user wants a different dish than the current recipe."""
        return await _choose_and_shop(ctx, wishes, avoid=(await get_state(ctx))["recipe"])

    async def get_recipe_steps(ctx: Context) -> str:
        """Use when the user asks how to cook the chosen recipe."""
        recipe = find_recipe((await get_state(ctx))["recipe"] or "", recipes)
        if recipe is None:
            return "We have not chosen a recipe yet. Tell me which ingredients you have."
        return f"How to cook {recipe.name}:\n" + "\n".join(recipe.steps)

    tools = [plan_meal, update_pantry, change_recipe, get_recipe_steps]
    # return_direct: the tool output is the chef's final answer, without an LLM rewrite
    return [FunctionTool.from_defaults(fn, return_direct=True) for fn in tools]

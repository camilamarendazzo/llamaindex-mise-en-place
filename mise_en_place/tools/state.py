"""Shape of the shared state, helpers to update it and to show it to the user."""

from llama_index.core.workflow import Context

from mise_en_place.domain.pantry import split_ingredients

INITIAL_STATE = {
    "pantry": [],
    "recipe": None,
    "recipe_ingredients": [],
    "shopping_list": [],
    "substitutions": {},
}


async def get_state(ctx: Context) -> dict:
    return await ctx.store.get("state")


async def update_state(ctx: Context, **changes) -> dict:
    """Apply changes to the shared state and return the new state."""
    state = await get_state(ctx)
    state.update(changes)
    await ctx.store.set("state", state)
    return state


def format_plan(state: dict) -> str:
    """User-facing summary of the meal plan, built from the state (never by the LLM)."""
    have, _ = split_ingredients(state["recipe_ingredients"], state["pantry"])
    swaps = ", ".join(f"use {new} instead of {old}" for old, new in state["substitutions"].items())
    return (
        f"Recipe: {state['recipe']}\n"
        f"You have: {', '.join(have) or 'nothing yet'}\n"
        f"Swaps: {swaps or 'none'}\n"
        f"To buy: {', '.join(state['shopping_list']) or 'nothing, you have everything!'}"
    )

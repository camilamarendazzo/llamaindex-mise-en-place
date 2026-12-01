"""Shopping tools: build the list of missing ingredients and apply substitutions."""

from llama_index.core.workflow import Context

from mise_en_place.domain.pantry import has_ingredient, split_ingredients
from mise_en_place.domain.recipes import normalize
from mise_en_place.tools.state import get_state, update_state


async def build_shopping_list(ctx: Context) -> str:
    """Compare the chosen recipe with the pantry and save the missing ingredients."""
    state = await get_state(ctx)
    if not state["recipe"]:
        return "No recipe has been chosen yet."
    have, missing = split_ingredients(state["recipe_ingredients"], state["pantry"])
    # A fresh list always starts without substitutions
    await update_state(ctx, shopping_list=missing, substitutions={})
    return (
        f"Recipe: {state['recipe']}\n"
        f"Pantry: {', '.join(state['pantry'])}\n"
        f"Already have: {', '.join(have) or 'nothing'}\n"
        f"Missing: {', '.join(missing) or 'nothing'}"
    )


async def add_substitution(ctx: Context, ingredient: str, substitute: str) -> str:
    """Replace a missing ingredient with a pantry item, removing it from the shopping list."""
    state = await get_state(ctx)
    ingredient, substitute = normalize(ingredient), normalize(substitute)
    # Guardrails: the model can only swap listed items for things the user really has
    if ingredient not in state["shopping_list"]:
        return f"'{ingredient}' is not on the shopping list: {', '.join(state['shopping_list'])}"
    if not has_ingredient(substitute, state["pantry"]):
        return f"'{substitute}' is not in the pantry: {', '.join(state['pantry'])}"

    shopping_list = [item for item in state["shopping_list"] if item != ingredient]
    substitutions = {**state["substitutions"], ingredient: substitute}
    await update_state(ctx, shopping_list=shopping_list, substitutions=substitutions)
    return f"Use {substitute} instead of {ingredient}. To buy: {', '.join(shopping_list) or 'nothing'}"

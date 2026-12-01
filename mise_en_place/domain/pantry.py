"""Pure ingredient matching between the pantry and a recipe (no LLM, easy to test)."""

from collections.abc import Iterable

from mise_en_place.domain.recipes import normalize


def _singular(word: str) -> str:
    """Very small singularizer, enough for ingredient names (eggs, tomatoes, lentils)."""
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def word_set(item: str) -> set[str]:
    """Singularized words of a name: "Canned Tomatoes" -> {"canned", "tomato"}."""
    return {_singular(word) for word in normalize(item).split()}


def clean_items(items: Iterable[str]) -> list[str]:
    """Normalize names and drop empties and duplicates, keeping the original order."""
    cleaned = (normalize(item) for item in items)
    return list(dict.fromkeys(item for item in cleaned if item))


def has_ingredient(ingredient: str, pantry: Iterable[str]) -> bool:
    """True when a pantry item covers the ingredient.

    Words are compared after singularizing, and one side may be more specific:
    "egg" matches "eggs", "chicken" matches "chicken breast",
    "tomatoes" matches "canned tomatoes".
    """
    needed = word_set(ingredient)
    for item in pantry:
        have = word_set(item)
        if have <= needed or needed <= have:
            return True
    return False


def split_ingredients(
    ingredients: Iterable[str], pantry: Iterable[str]
) -> tuple[list[str], list[str]]:
    """Split recipe ingredients into (have, missing) for the given pantry."""
    pantry = list(pantry)
    have, missing = [], []
    for ingredient in ingredients:
        (have if has_ingredient(ingredient, pantry) else missing).append(ingredient)
    return have, missing

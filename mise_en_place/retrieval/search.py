"""Find and pick a recipe in code: vector search plus fixed, predictable rules.

Testing showed a 3B model does not reliably pick the best candidate, even when told
to "pick candidate 1", so the selection lives here instead of in an agent.
"""

import re
from dataclasses import dataclass

from llama_index.core.retrievers import BaseRetriever

from mise_en_place.domain.pantry import split_ingredients, word_set
from mise_en_place.domain.recipes import Recipe

NEGATIONS = {"no", "without", "not"}


@dataclass(frozen=True)
class Candidate:
    recipe: Recipe
    missing: list[str]


def parse_wishes(wishes: str) -> tuple[set[str], set[str]]:
    """Split wishes into (wanted, unwanted) words: "soup, no rice" -> ({"soup"}, {"rice"})."""
    wanted, unwanted = set(), set()
    words = re.findall(r"[a-z]+", wishes.lower())
    for previous, word in zip([""] + words, words):
        if word in NEGATIONS:
            continue
        (unwanted if previous in NEGATIONS else wanted).update(word_set(word))
    return wanted, unwanted


async def find_candidates(
    retriever: BaseRetriever, recipes: dict[str, Recipe], pantry: list[str], wishes: str
) -> list[Candidate]:
    """Search the cookbook with the wishes and the pantry; sort by fewest missing."""
    query = f"{wishes} {' '.join(pantry)}".strip()
    candidates = []
    for result in await retriever.aretrieve(query):
        recipe = recipes[result.metadata["name"].lower()]
        _, missing = split_ingredients(recipe.ingredients, pantry)
        candidates.append(Candidate(recipe, missing))
    # Stable sort: ties keep the search (relevance) order
    return sorted(candidates, key=lambda candidate: len(candidate.missing))


def pick_recipe(candidates: list[Candidate], wishes: str, avoid: str | None) -> Recipe | None:
    """Pick a candidate: skip avoided and unwanted ones, prefer a name matching a wish."""
    wanted, unwanted = parse_wishes(wishes)
    allowed = [
        candidate
        for candidate in candidates
        if candidate.recipe.name != avoid
        and not unwanted & _recipe_words(candidate.recipe)
    ]
    for candidate in allowed:
        if wanted & word_set(candidate.recipe.name):
            return candidate.recipe
    return allowed[0].recipe if allowed else None


def _recipe_words(recipe: Recipe) -> set[str]:
    """All words of a recipe's name and ingredients, for "no rice"-style exclusions."""
    words = word_set(recipe.name)
    for ingredient in recipe.ingredients:
        words |= word_set(ingredient)
    return words

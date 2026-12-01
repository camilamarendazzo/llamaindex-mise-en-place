"""Parse recipe Markdown files into structured data, without any LLM."""

from dataclasses import dataclass
from pathlib import Path

from mise_en_place.config import RECIPES_DIR

@dataclass(frozen=True)
class Recipe:
    name: str
    description: str
    ingredients: tuple[str, ...]
    steps: tuple[str, ...]
    text: str


def normalize(item: str) -> str:
    """Lowercase and trim a name so values from the user and the LLM compare reliably."""
    return item.strip().lower()


def _section(lines: list[str], heading: str) -> list[str]:
    """Return the non-empty lines under a '## heading', up to the next heading."""
    found, in_section = [], False
    for line in lines:
        if line.startswith("## "):
            in_section = line[3:].strip().lower() == heading
        elif in_section and line:
            found.append(line)
    return found


def parse_recipe(path: Path) -> Recipe:
    """Build a Recipe from a file: '# Title', a description line, then sections."""
    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    name = lines[0].lstrip("#").strip()
    description = next((line for line in lines[1:] if line and not line.startswith("#")), "")
    # Ingredient bullets are '- name: quantity'; keep only the name
    ingredients = tuple(
        normalize(line[2:].split(":")[0])
        for line in _section(lines, "ingredients")
        if line.startswith("- ")
    )
    steps = tuple(_section(lines, "steps"))
    return Recipe(name, description, ingredients, steps, text)


def load_recipes(recipes_dir: Path = RECIPES_DIR) -> dict[str, Recipe]:
    """Load every recipe in the folder, keyed by normalized name."""
    recipes = (parse_recipe(path) for path in sorted(recipes_dir.glob("*.md")))
    return {normalize(recipe.name): recipe for recipe in recipes}


def find_recipe(name: str, recipes: dict[str, Recipe]) -> Recipe | None:
    """Find a recipe by name, tolerating case and partial names written by the LLM."""
    key = normalize(name)
    if key in recipes:
        return recipes[key]
    matches = [recipe for k, recipe in recipes.items() if key in k or k in key]
    # Only accept a partial match when it is unambiguous
    return matches[0] if len(matches) == 1 else None

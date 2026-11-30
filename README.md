# Mise en Place

A small **multi-agent recipe assistant** built with [LlamaIndex](https://developers.llamaindex.ai/)
that runs fully local on a **3B model** (`qwen2.5:3b` via [Ollama](https://ollama.com/)).

Tell the chef what is in your kitchen. It picks a recipe from its cookbook, suggests
swaps with what you already have, and writes your shopping list. Then keep chatting:
add or remove ingredients, ask for another dish, or ask how to cook it.

```text
You: Hi! What can you do?
Chef: I can help you plan a meal based on the ingredients you have, suggest changes
to your recipe, or provide cooking steps. How can I assist you today?

You: I have eggs, spinach, onion and rice. What can I cook?
  · chef_agent is thinking...
  · shopping_agent is thinking...
  · build_shopping_list()
  · add_substitution(ingredient='garlic', substitute='onion')
  · plan_meal(items=['eggs', 'spinach', 'onion', 'rice'])

Chef: Recipe: Spinach Fried Rice
You have: rice, eggs, spinach, onion
Swaps: use onion instead of garlic
To buy: soy sauce

You: How do I cook it?
  · chef_agent is thinking...
  · get_recipe_steps()

Chef: How to cook Spinach Fried Rice:
1. Fry the chopped onion and garlic in a hot pan for 2 minutes.
2. Add the rice and stir-fry until it starts to crisp.
3. Push the rice aside, scramble the eggs in the pan, then mix them in.
4. Add the spinach and soy sauce and cook until the spinach wilts.
```

## How it works

Two agents in the **orchestrator (supervisor) pattern**, plus a recipe search done in code.
The chef talks to the user and is the entry point of every turn; it understands *what*
the user wants, and its tools do the rest.

```mermaid
flowchart TD
    U([User]) --> C[chef_agent<br/>picks ONE tool per message]
    C --> PM[plan_meal]
    C --> UP[update_pantry]
    C --> CR[change_recipe]
    C --> RS[get_recipe_steps]
    PM & CR --> SEARCH[Recipe search in code<br/>vector search + selection rules]
    SEARCH -. RAG .-> DB[(Chroma<br/>recipe index)]
    SEARCH --> S[shopping_agent<br/>build_shopping_list + add_substitution]
    UP --> S
    S & RS --> A([Answer built from the shared state])
```

| Part | Decides | How |
|---|---|---|
| `chef_agent` (LLM) | What the user wants: one intent per message, or small talk | Tools: `plan_meal`, `update_pantry`, `change_recipe`, `get_recipe_steps` |
| `shopping_agent` (LLM) | Which missing ingredients can be swapped with pantry items | Tools: `build_shopping_list`, `add_substitution` |
| Recipe search (code) | Which recipe fits the pantry and the wishes | Vector search, then: skip the current recipe and unwanted ones ("no rice"), prefer a name that matches a wish ("soup"), else the fewest missing ingredients |

- **Conversation:** one `Context` and one chat memory are reused for the whole session,
  so the chef remembers the pantry and the recipe across turns.
- **Shared state:** tools read and write a state dict (pantry, recipe, substitutions,
  shopping list) in the chef's `Context`. The shopping agent runs in its own `Context`
  (a fresh, focused memory) on a copy of the state, which is written back when it
  finishes ([`orchestration.py`](mise_en_place/orchestration.py)).
- **Answers from data:** the chef's tools use `return_direct=True`, so their output,
  built from the state, *is* the answer. The LLM never rewrites recipes or lists.
- **Guardrails:** a swap is only accepted if the replacement is in the pantry and the pair
  is in an allowed list; recipe names and ingredients are validated in code.
- **RAG:** recipes are Markdown files embedded with `BAAI/bge-small-en-v1.5` into a
  persistent Chroma collection.

## Lessons from building on a 3B model

The design was shaped by testing each version turn by turn. It started as three agents
handing off to each other with LlamaIndex's `AgentWorkflow`, and ended as **"the LLM
decides the intent, Python does the precise work"**.

| Observed with 3B | Fix |
|---|---|
| After a hand-off, the last agent keeps the conversation and gets stuck | Orchestrator pattern: control always returns to the chef |
| Planning a chain of 3+ tool calls fails (wrong order, skipped steps) | One tool per intent; each tool runs its steps in a fixed order in code |
| Final answers invent cooking steps and ingredients | `return_direct=True`: the tool output, built from the state, is the answer |
| A recipe agent did not pick the best search result, even when told "pick candidate 1" | Recipe selection moved to code, with simple, testable rules |
| Open-ended substitutions produced odd swaps (even Chinese words) | A closed list of allowed swaps, plus a pantry check in the tool |
| With the state injected into each message, the chef echoed prompt text and replied empty | The chef gets only the user's message (`state_prompt="{msg}"`); tools read the state |
| Sub-agents sometimes loop on the same tool | `max_iterations` cap with `early_stopping_method="generate"` |
| Greetings sometimes trigger a meal plan | Guard in `plan_meal`: no ingredients, no plan |

Strict, numbered instructions with examples worked well for **choosing tools and tool
sequences**. They did not stop the model from improvising **free text** or from
**comparing options**, which is why facts and selections never go through the LLM.

## Setup

Requirements: Python 3.11+ and [Ollama](https://ollama.com/download).

```bash
ollama pull qwen2.5:3b

python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Usage

```bash
python -m mise_en_place            # chat (type 'exit' to leave)
python -m mise_en_place --debug    # also print the shared state after each turn
python -m mise_en_place --rebuild  # re-embed the recipes after editing data/recipes
```

The first run downloads the embedding model and indexes the recipes. On a CPU, expect
about 10-30 seconds per turn, and up to a minute when a new recipe is planned. With the
8K context window, Ollama uses about 2.4 GB of RAM for the model.

Settings live in [`mise_en_place/config.py`](mise_en_place/config.py). To try a bigger
model, set `LLM_MODEL = "qwen2.5:7b"` (after `ollama pull qwen2.5:7b`). It is slower, and
should be better at extracting every detail from a message (not benchmarked here).

## Adding recipes

Add a Markdown file to `data/recipes/` and run once with `--rebuild`:

```markdown
# Recipe Name

One-line description.

## Ingredients
- ingredient name: quantity

## Steps
1. First step.
```

## Project structure

```text
mise_en_place/
  __main__.py        command-line chat loop
  agents.py          the chef orchestrator and the shopping sub-agent
  orchestration.py   runs a sub-agent on the chef's shared state
  prompts.py         system prompts
  tools/             chef and shopping tools, and the shared state
  recipe_search.py   recipe search and selection rules (no LLM)
  recipe_index.py    Chroma vector index over the recipes
  recipes.py         Markdown recipe parser (no LLM)
  pantry.py          ingredient matching (no LLM)
  config.py          models, paths, limits
data/recipes/        the cookbook
examples/            learning examples (see below)
```

## Learning examples

Written while following the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
(unit 2, LlamaIndex):

- `examples/rag_agent/`: ingestion pipeline, query engine with a faithfulness check, an
  agent with memory, and tool types (`FunctionTool`, `QueryEngineTool`, utility tools)
- `examples/workflow_basics/`: a custom `Workflow` with events, a loop and `Context` state
- `examples/multi_agent_basics/`: `AgentWorkflow` with two agents and a hand-off

## Limitations

- The chef sometimes drops details when filling tool arguments: from "I also have butter
  and parmesan" it may only add butter, or forget the wish in "something different,
  maybe a soup". Use `--debug` to see what was saved.
- A small cookbook (8 recipes) and English only.
- Ingredient matching is word-based (`egg` matches `eggs`, `chicken` matches
  `chicken breast`), not semantic.
- The conversation lives in memory for one session.

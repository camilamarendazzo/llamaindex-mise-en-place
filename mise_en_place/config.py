"""Central settings: models, paths and retrieval options."""

from pathlib import Path

# Project root (one level above this package)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data
RECIPES_DIR = BASE_DIR / "data" / "recipes"
DB_DIR = BASE_DIR / "db"
COLLECTION_NAME = "recipes"

# Models
LLM_MODEL = "qwen2.5:3b"
LLM_TIMEOUT = 120.0
# Low temperature keeps a small model's tool calls and handoffs predictable
LLM_TEMPERATURE = 0.1
# Ollama reserves memory for the whole window; our prompts are small, so 8K saves ~1 GB RAM
LLM_CONTEXT_WINDOW = 8192
# Safety net: a sub-agent stops looping after this many steps and answers anyway
SUB_AGENT_MAX_ITERATIONS = 6
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Retrieval: how many candidate recipes a search returns
SEARCH_TOP_K = 3

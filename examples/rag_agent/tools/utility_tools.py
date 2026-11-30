from pathlib import Path

from llama_index.core import Settings, SimpleDirectoryReader
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.ondemand_loader_tool import OnDemandLoaderTool
from llama_index.core.tools.tool_spec.load_and_search import LoadAndSearchToolSpec
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# The example data lives in examples/rag_agent/data, one level above this file
DATA_DIR = Path(__file__).parent.parent / "data"

# Both utility tools build an index and query engine internally,
# so they read the LLM and embed model from the global Settings
# (otherwise LlamaIndex falls back to OpenAI).
Settings.llm = Ollama(model="qwen2.5:3b", request_timeout=120.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")


def on_demand_loader_example() -> None:
    """OnDemandLoaderTool: load + index + query in a single tool call."""
    reader = SimpleDirectoryReader(input_dir=DATA_DIR)
    tool = OnDemandLoaderTool.from_defaults(
        reader,
        name="new_york_history_loader",
        description="Loads the New York history files and answers a question about them.",
    )
    # query_str is required; any other kwargs are forwarded to reader.load_data()
    output = tool.call(query_str="Who occupied New York during the war?")
    print(f"[OnDemandLoaderTool] {output.content}\n")


def read_history_file(file_name: str) -> str:
    """Returns the full text of a history file (can be too large for the LLM context)."""
    return (Path(DATA_DIR) / file_name).read_text(encoding="utf-8")


def load_and_search_example() -> None:
    """LoadAndSearchToolSpec: splits an existing tool into a load tool and a search tool."""
    base_tool = FunctionTool.from_defaults(
        read_history_file,
        name="read_history_file",
        description="Reads a history file from the data folder.",
    )
    load_tool, search_tool = LoadAndSearchToolSpec.from_defaults(base_tool).to_tool_list()
    print(f"Generated tools: {load_tool.metadata.name}, {search_tool.metadata.name}")

    # 1. The load tool calls the wrapped tool and indexes its (large) output
    print(load_tool.call(file_name="new_york_campaign.txt").content)
    # 2. The search tool queries that index, so only relevant chunks reach the LLM
    output = search_tool.call(query="Which battles were fought in the campaign?")
    print(f"[LoadAndSearchToolSpec] {output.content}")


if __name__ == "__main__":
    on_demand_loader_example()
    load_and_search_example()

import asyncio
from pathlib import Path

import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.evaluation import FaithfulnessEvaluator
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

# Paths are relative to this file, so the script works from any folder
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "db"
COLLECTION_NAME = "data"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL = "qwen2.5:3b"
QUESTION = "What battles took place in New York City in the American Revolution?"


async def ingest(vector_store, embed_model) -> None:
    """Load documents from DATA_DIR, chunk and embed them into the vector store."""
    # This component can load files and convert them into Document objects that LlamaIndex can work with.
    documents = SimpleDirectoryReader(input_dir=DATA_DIR).load_data()

    pipeline = IngestionPipeline(
        transformations=[
            # Breaks down documents into chunks (nodes)
            SentenceSplitter(chunk_overlap=0),
            # Converts text into embeddings
            embed_model,
        ],
        vector_store=vector_store,
    )
    nodes = await pipeline.arun(documents=documents)
    print(f"Ingested {len(documents)} documents into {len(nodes)} nodes.")


async def main() -> None:
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

    # Create (or reuse) a persistent collection for storing the embeddings
    db = chromadb.PersistentClient(path=str(DB_DIR))
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # Only ingest on the first run to avoid duplicated embeddings
    if chroma_collection.count() == 0:
        await ingest(vector_store, embed_model)
    else:
        print(f"Reusing {chroma_collection.count()} stored embeddings.")

    # llm= expects an LLM object, not a model name string
    llm = Ollama(model=MODEL, request_timeout=120.0)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    query_engine = index.as_query_engine(llm=llm, response_mode="tree_summarize")

    response = await query_engine.aquery(QUESTION)
    print(f"\nQuestion: {QUESTION}\nAnswer: {response}\n")

    # Evaluation tools to assess response quality
    evaluator = FaithfulnessEvaluator(llm=llm)
    eval_result = await evaluator.aevaluate_response(response=response)
    print(f"Faithfulness passing: {eval_result.passing}")


if __name__ == "__main__":
    asyncio.run(main())

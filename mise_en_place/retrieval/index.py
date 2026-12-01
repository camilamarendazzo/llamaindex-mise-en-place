"""Vector index over the recipe files, used to find recipes that match a pantry.

Run directly to check retrieval (embeddings only, no Ollama needed):
    python -m mise_en_place.retrieval.index "eggs spinach rice" [--rebuild]
"""

import sys

import chromadb
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from mise_en_place.config import COLLECTION_NAME, DB_DIR, EMBED_MODEL_NAME, SEARCH_TOP_K
from mise_en_place.domain.recipes import Recipe, load_recipes


def _to_document(recipe: Recipe) -> Document:
    """One document per recipe: recipes are short, so each one fits in a single chunk."""
    return Document(text=recipe.text, metadata={"name": recipe.name})


def build_retriever(rebuild: bool = False) -> BaseRetriever:
    """Return a retriever over the recipes, embedding them only on the first run."""
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if rebuild:
        # get_or_create first, so delete never fails on a missing collection
        db.get_or_create_collection(COLLECTION_NAME)
        db.delete_collection(COLLECTION_NAME)

    collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    if collection.count() == 0:
        documents = [_to_document(recipe) for recipe in load_recipes().values()]
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            documents, storage_context=storage_context, embed_model=embed_model
        )
        print(f"Indexed {len(documents)} recipes.")
    else:
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    return index.as_retriever(similarity_top_k=SEARCH_TOP_K)


def _demo() -> None:
    """Print the best-matching recipes and their parsed ingredients for a query."""
    args = [arg for arg in sys.argv[1:] if arg != "--rebuild"]
    query = args[0] if args else "eggs spinach onion rice"
    retriever = build_retriever(rebuild="--rebuild" in sys.argv)
    recipes = load_recipes()

    print(f"\nQuery: {query}")
    for result in retriever.retrieve(query):
        name = result.metadata["name"]
        ingredients = ", ".join(recipes[name.lower()].ingredients)
        print(f"  {result.score:.3f}  {name}: {ingredients}")


if __name__ == "__main__":
    _demo()

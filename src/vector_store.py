"""
Vector Store Module for Multi-PDF RAG Assistant.

This module provides functionality to create, manage, and interact with a FAISS vector store
for storing and retrieving document embeddings.
"""

import logging
import os
from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Configure logger
logger = logging.getLogger(__name__)


def create_vector_store(documents: List[Document],
                       embedding_model: str = "text-embedding-004") -> Optional[FAISS]:
    """
    Create a FAISS vector store from a list of documents.

    Args:
        documents (List[Document]): List of LangChain Document objects to embed.
        embedding_model (str): Name of the Google Generative AI embedding model to use.

    Returns:
        Optional[FAISS]: FAISS vector store instance or None if creation fails.
    """
    if not documents:
        logger.warning("No documents provided to create vector store.")
        return None

    try:
        logger.info(f"Creating vector store with {len(documents)} documents...")
        embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
        vector_store = FAISS.from_documents(documents, embeddings)
        logger.info(f"Vector store created successfully with {vector_store.index.ntotal} vectors.")
        return vector_store
    except Exception as e:
        logger.error(f"Failed to create vector store: {str(e)}", exc_info=True)
        return None


def save_vector_store(vector_store: FAISS, path: str) -> bool:
    """
    Save a FAISS vector store to disk.

    Args:
        vector_store (FAISS): The vector store to save.
        path (str): Directory path where the vector store should be saved.

    Returns:
        bool: True if saving was successful, False otherwise.
    """
    try:
        os.makedirs(path, exist_ok=True)
        vector_store.save_local(path)
        logger.info(f"Vector store saved successfully to {path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save vector store to {path}: {str(e)}", exc_info=True)
        return False


def load_vector_store(path: str,
                     embedding_model: str = "text-embedding-004") -> Optional[FAISS]:
    """
    Load a FAISS vector store from disk.

    Args:
        path (str): Directory path where the vector store is saved.
        embedding_model (str): Name of the Google Generative AI embedding model used.

    Returns:
        Optional[FAISS]: Loaded vector store instance or None if loading fails.
    """
    if not os.path.exists(path):
        logger.error(f"Vector store path does not exist: {path}")
        return None

    try:
        logger.info(f"Loading vector store from {path}...")
        embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
        vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
        logger.info(f"Vector store loaded successfully with {vector_store.index.ntotal} vectors.")
        return vector_store
    except Exception as e:
        logger.error(f"Failed to load vector store from {path}: {str(e)}", exc_info=True)
        return None


def add_documents_to_vector_store(vector_store: FAISS,
                                 documents: List[Document]) -> bool:
    """
    Add additional documents to an existing vector store.

    Args:
        vector_store (FAISS): Existing vector store to add documents to.
        documents (List[Document]): List of documents to add.

    Returns:
        bool: True if documents were added successfully, False otherwise.
    """
    if not documents:
        logger.warning("No documents provided to add to vector store.")
        return False

    try:
        logger.info(f"Adding {len(documents)} documents to vector store...")
        vector_store.add_documents(documents)
        logger.info(f"Documents added successfully. Total vectors: {vector_store.index.ntotal}")
        return True
    except Exception as e:
        logger.error(f"Failed to add documents to vector store: {str(e)}", exc_info=True)
        return False


def similarity_search(vector_store: FAISS,
                     query: str,
                     k: int = 4) -> List[Document]:
    """
    Perform similarity search on the vector store.

    Args:
        vector_store (FAISS): Vector store to search.
        query (str): Query text to search for.
        k (int): Number of similar documents to return.

    Returns:
        List[Document]: List of documents most similar to the query.
    """
    try:
        logger.info(f"Performing similarity search for query: '{query[:50]}...' (k={k})")
        results = vector_store.similarity_search(query, k=k)
        logger.info(f"Found {len(results)} similar documents.")
        return results
    except Exception as e:
        logger.error(f"Failed to perform similarity search: {str(e)}", exc_info=True)
        return []


def similarity_search_with_score(vector_store: FAISS,
                                query: str,
                                k: int = 4) -> List[Tuple[Document, float]]:
    """
    Perform similarity search with scores on the vector store.

    Args:
        vector_store (FAISS): Vector store to search.
        query (str): Query text to search for.
        k (int): Number of similar documents to return.

    Returns:
        List[Tuple[Document, float]]: List of (document, score) tuples most similar to the query.
    """
    try:
        logger.info(f"Performing similarity search with score for query: '{query[:50]}...' (k={k})")
        results = vector_store.similarity_search_with_score(query, k=k)
        logger.info(f"Found {len(results)} similar documents with scores.")
        return results
    except Exception as e:
        logger.error(f"Failed to perform similarity search with score: {str(e)}", exc_info=True)
        return []
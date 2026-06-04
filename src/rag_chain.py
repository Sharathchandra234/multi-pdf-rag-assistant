"""
RAG Chain Module for Multi-PDF RAG Assistant.

This module provides functionality to create and manage a Retrieval-Augmented Generation (RAG)
chain using LangChain, Google Gemini Pro for generation, and FAISS for vector storage.
"""

import logging
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# Configure logger
logger = logging.getLogger(__name__)


def format_docs(docs: List[Document]) -> str:
    """
    Format a list of documents into a single string for context.

    Args:
        docs (List[Document]): List of documents to format.

    Returns:
        str: Formatted string containing the concatenated page content of all documents.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(
    vector_store: FAISS,
    model_name: str = "gemini-2.5-flash",
    temperature: float = 0.7,
    max_output_tokens: int = 2048,
    top_p: float = 0.95,
    top_k: int = 40,
) -> Optional[object]:
    """
    Create a RAG chain for question answering.

    Args:
        vector_store (FAISS): The vector store to use for retrieval.
        model_name (str): Name of the Google Generative AI model to use.
        temperature (float): Sampling temperature for generation.
        max_output_tokens (int): Maximum number of tokens to generate.
        top_p (float): Top-p sampling parameter.
        top_k (int): Top-k sampling parameter.

    Returns:
        Optional[object]: A LangChain Runnable sequence representing the RAG chain,
                         or None if creation fails.
    """
    if vector_store is None:
        logger.error("Vector store is None. Cannot create RAG chain.")
        return None

    try:
        logger.info(f"Creating RAG chain with model: {model_name}")

        # Initialize the language model
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            max_output_tokens=max_output_tokens,
            top_p=top_p,
            top_k=top_k,
            convert_system_message_to_human=True
        )

        # Define the prompt template
        template = """
        You are an assistant for question-answering tasks.
        Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know.
        Use three sentences maximum and keep the answer concise.

        Context: {context}
        Question: {question}
        """

        prompt = PromptTemplate.from_template(template)

        # Create the retriever from the vector store
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})

        # Build the RAG chain using LCEL
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        logger.info("RAG chain created successfully.")
        return rag_chain

    except Exception as e:
        logger.error(f"Failed to create RAG chain: {str(e)}", exc_info=True)
        return None


def query_rag_chain(rag_chain: object, question: str) -> Optional[str]:
    """
    Query the RAG chain with a question.

    Args:
        rag_chain (object): The RAG chain to query.
        question (str): The question to ask.

    Returns:
        Optional[str]: The generated answer, or None if an error occurs.
    """
    if rag_chain is None:
        logger.error("RAG chain is None. Cannot perform query.")
        return None

    if not question or not question.strip():
        logger.warning("Empty question provided.")
        return None

    try:
        logger.info(f"Querying RAG chain with question: {question[:100]}...")
        answer = rag_chain.invoke(question)
        logger.info(f"Received answer: {answer[:100]}...")
        return answer
    except Exception as e:
        logger.error(f"Failed to query RAG chain: {str(e)}", exc_info=True)
        return None
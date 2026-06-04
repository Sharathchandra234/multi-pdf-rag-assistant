"""
PDF Loading Module for Multi-PDF RAG Assistant.

This module provides functionality to load and extract text from multiple PDF files
using PyPDFLoader from LangChain, with error handling, logging, and text splitting.
"""

import logging
import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configure logger
logger = logging.getLogger(__name__)


def load_pdfs_from_directory(directory_path: str) -> List[Document]:
    """
    Load all PDF files from a specified directory, extract text, and split into chunks.

    Args:
        directory_path (str): Path to the directory containing PDF files.

    Returns:
        List[Document]: List of LangChain Document objects containing extracted text
                       and metadata from all successfully loaded and split PDFs.
    """
    if not os.path.isdir(directory_path):
        logger.error(f"The provided path '{directory_path}' is not a valid directory.")
        return []

    pdf_files = [f for f in os.listdir(directory_path) if f.lower().endswith('.pdf')]
    if not pdf_files:
        logger.warning(f"No PDF files found in directory: {directory_path}")
        return []

    documents = []
    for pdf_file in pdf_files:
        file_path = os.path.join(directory_path, pdf_file)
        try:
            logger.info(f"Loading PDF: {pdf_file}")
            loader = PyPDFLoader(file_path)
            pdf_documents = loader.load()
            documents.extend(pdf_documents)
            logger.info(f"Successfully loaded {len(pdf_documents)} pages from {pdf_file}")
        except Exception as e:
            logger.error(f"Failed to load PDF '{pdf_file}': {str(e)}", exc_info=True)
            continue

    logger.info(f"Total pages loaded: {len(documents)} from {len(pdf_files)} PDF files")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunked_documents = text_splitter.split_documents(documents)
    logger.info(f"Split into {len(chunked_documents)} chunks.")

    return chunked_documents


def load_pdfs_from_paths(pdf_paths: List[str]) -> List[Document]:
    """
    Load PDF files from a list of file paths, extract text, and split into chunks.

    Args:
        pdf_paths (List[str]): List of absolute or relative paths to PDF files.

    Returns:
        List[Document]: List of LangChain Document objects from all successfully loaded and split PDFs.
    """
    documents = []
    for pdf_path in pdf_paths:
        if not os.path.isfile(pdf_path):
            logger.warning(f"File not found: {pdf_path}")
            continue
        if not pdf_path.lower().endswith('.pdf'):
            logger.warning(f"Skipping non-PDF file: {pdf_path}")
            continue

        try:
            logger.info(f"Loading PDF: {os.path.basename(pdf_path)}")
            loader = PyPDFLoader(pdf_path)
            pdf_documents = loader.load()
            documents.extend(pdf_documents)
            logger.info(f"Successfully loaded {len(pdf_documents)} pages from {os.path.basename(pdf_path)}")
        except Exception as e:
            logger.error(f"Failed to load PDF '{os.path.basename(pdf_path)}': {str(e)}", exc_info=True)
            continue

    logger.info(f"Total pages loaded: {len(documents)} from {len([p for p in pdf_paths if p.lower().endswith('.pdf') and os.path.isfile(p)])} PDF files")

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunked_documents = text_splitter.split_documents(documents)
    logger.info(f"Split into {len(chunked_documents)} chunks.")

    return chunked_documents
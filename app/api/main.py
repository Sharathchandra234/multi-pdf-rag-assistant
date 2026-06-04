"""
FastAPI Backend for Multi-PDF RAG Assistant.

This module provides REST API endpoints for uploading PDF files,
processing them, and asking questions based on their content using RAG.
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import List
import logging

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import our custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from pdf_loader import load_pdfs_from_paths
from vector_store import create_vector_store, save_vector_store, similarity_search
from rag_chain import create_rag_chain, query_rag_chain
from config import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Multi-PDF RAG Assistant API",
    description="API for uploading PDFs and asking questions based on their content",
    version="1.0.0"
)

# Global variables to store the vector store and RAG chain
vector_store = None
rag_chain = None

# Pydantic models for request/response
class UploadResponse(BaseModel):
    message: str
    num_files: int
    num_chunks: int

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Multi-PDF RAG Assistant API is running"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

@app.post("/upload", response_model=UploadResponse)
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Upload and process PDF files.

    Args:
        files: List of uploaded PDF files

    Returns:
        UploadResponse: Message indicating success and number of files/chunks processed
    """
    global vector_store, rag_chain

    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Validate file types
    for file in files:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not a PDF")

    # Save uploaded files to temporary directory
    temp_dir = tempfile.mkdtemp()
    file_paths = []

    try:
        for file in files:
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            file_paths.append(file_path)

        # Load and process PDFs
        documents = load_pdfs_from_paths(file_paths)

        if not documents:
            raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded PDFs")

        # Create vector store
        vector_store = create_vector_store(documents)

        if vector_store is None:
            raise HTTPException(status_code=500, detail="Failed to create vector store")

        # Save vector store
        if not save_vector_store(vector_store, config.VECTOR_STORE_PATH):
            raise HTTPException(status_code=500, detail="Failed to save vector store")

        # Create RAG chain
        rag_chain = create_rag_chain(
            vector_store,
            model_name=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
            top_p=config.LLM_TOP_P,
            top_k=config.LLM_TOP_K
        )

        if rag_chain is None:
            raise HTTPException(status_code=500, detail="Failed to create RAG chain")

        return UploadResponse(
            message="Files processed successfully",
            num_files=len(files),
            num_chunks=len(documents)
        )

    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing files: {str(e)}")
    finally:
        # Clean up temporary directory
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """
    Ask a question based on the processed documents.

    Args:
        request: AskRequest containing the question

    Returns:
        AskResponse: Generated answer
    """
    global rag_chain

    if rag_chain is None:
        raise HTTPException(status_code=400, detail="No documents have been processed yet. Please upload files first.")

    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        answer = query_rag_chain(rag_chain, request.question)

        if answer is None:
            raise HTTPException(status_code=500, detail="Failed to generate answer")

        return AskResponse(answer=answer)

    except Exception as e:
        logger.error(f"Error processing question: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")
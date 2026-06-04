"""
Streamlit Application for Multi-PDF RAG Assistant.

This module provides a user-friendly web interface for uploading PDF files,
processing them, and asking questions based on their content using RAG.
"""

import streamlit as st
import os
import tempfile
from pathlib import Path
import logging

# Import our custom modules
import sys
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from pdf_loader import load_pdfs_from_directory, load_pdfs_from_paths
from vector_store import create_vector_store, save_vector_store, load_vector_store, similarity_search
from rag_chain import create_rag_chain, query_rag_chain
from config import config

# Configure logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL))
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Multi-PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

def main():
    """Main function to run the Streamlit application."""
    st.title("📚 Multi-PDF RAG Assistant")
    st.markdown("Upload PDF files, process them, and ask questions based on their content.")

    # Sidebar for file upload and processing
    with st.sidebar:
        st.header("📁 Document Management")

        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to process"
        )

        # Process button
        if st.button("🔄 Process Documents", type="primary"):
            if uploaded_files:
                process_uploaded_files(uploaded_files)
            else:
                st.warning("Please upload at least one PDF file.")

        # Clear button
        if st.button("🗑️ Clear All Data"):
            clear_session_state()
            st.success("All data cleared!")

    # Main content area
    tab1, tab2 = st.tabs(["💬 Ask Questions", "📊 Document Info"])

    with tab1:
        display_question_interface()

    with tab2:
        display_document_info()

def process_uploaded_files(uploaded_files):
    """Process uploaded PDF files and create vector store."""
    with st.spinner("Processing PDF files..."):
        # Save uploaded files to temporary directory
        temp_dir = tempfile.mkdtemp()
        file_paths = []

        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(file_path)

        try:
            # Load PDFs
            documents = load_pdfs_from_paths(file_paths)

            if not documents:
                st.error("No text could be extracted from the uploaded PDFs.")
                return

            st.info(f"Extracted text from {len(documents)} document chunks.")

            # Create vector store
            vector_store = create_vector_store(documents)

            if vector_store is None:
                st.error("Failed to create vector store.")
                return

            # Save vector store
            if save_vector_store(vector_store, config.VECTOR_STORE_PATH):
                st.session_state.vector_store = vector_store

                # Create RAG chain
                rag_chain = create_rag_chain(
                    vector_store,
                    model_name=config.LLM_MODEL,
                    temperature=config.LLM_TEMPERATURE,
                    max_output_tokens=config.LLM_MAX_OUTPUT_TOKENS,
                    top_p=config.LLM_TOP_P,
                    top_k=config.LLM_TOP_K
                )

                if rag_chain is not None:
                    st.session_state.rag_chain = rag_chain
                    st.session_state.processed_files = [f.name for f in uploaded_files]
                    st.success(f"Successfully processed {len(uploaded_files)} PDF file(s)!")
                else:
                    st.error("Failed to create RAG chain.")
            else:
                st.error("Failed to save vector store.")

        except Exception as e:
            st.error(f"An error occurred during processing: {str(e)}")
            logger.error(f"Error processing files: {str(e)}", exc_info=True)

def display_question_interface():
    """Display the question and answer interface."""
    st.header("❓ Ask Questions")

    if st.session_state.rag_chain is None:
        st.info("Please upload and process PDF files first to enable question answering.")
        return

    # Question input
    question = st.text_input(
        "Enter your question:",
        placeholder="What is the main topic discussed in the documents?",
        key="question_input"
    )

    # Ask button
    if st.button("🔍 Ask Question", type="primary"):
        if question.strip():
            with st.spinner("Generating answer..."):
                answer = query_rag_chain(st.session_state.rag_chain, question)

                if answer:
                    st.markdown("### 💡 Answer")
                    st.write(answer)

                    # Show retrieved documents
                    with st.expander("🔍 View Retrieved Context"):
                        docs = similarity_search(st.session_state.vector_store, question, k=4)
                        for i, doc in enumerate(docs, 1):
                            st.markdown(f"**Context {i}:**")
                            st.write(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                            st.divider()
                else:
                    st.error("Failed to generate an answer. Please try again.")
        else:
            st.warning("Please enter a question.")

def display_document_info():
    """Display information about processed documents."""
    st.header("📊 Document Information")

    if not st.session_state.processed_files:
        st.info("No documents have been processed yet.")
        return

    st.subheader("Processed Files")
    for file_name in st.session_state.processed_files:
        st.text(f"📄 {file_name}")

    if st.session_state.vector_store:
        st.subheader("Vector Store Info")
        st.text(f"Total vectors: {st.session_state.vector_store.index.ntotal}")
        st.text(f"Stored at: {config.VECTOR_STORE_PATH}")

def clear_session_state():
    """Clear all session state variables."""
    st.session_state.vector_store = None
    st.session_state.rag_chain = None
    st.session_state.processed_files = []

    # Clear vector store files
    vector_store_path = Path(config.VECTOR_STORE_PATH)
    if vector_store_path.exists():
        import shutil
        shutil.rmtree(vector_store_path)
        vector_store_path.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    main()
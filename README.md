# Multi-PDF RAG Assistant

## Overview

Multi-PDF RAG Assistant is a Retrieval-Augmented Generation (RAG) application that enables users to upload multiple PDF documents and interact with them using natural language queries.

The system combines document processing, semantic search, vector databases, and Large Language Models (LLMs) to generate context-aware answers grounded in uploaded documents.

Built using LangChain, FAISS, HuggingFace Embeddings, Google Gemini 2.5 Flash, and Streamlit.

---

## Features

* Upload and process multiple PDF documents
* Automatic text extraction and document chunking
* Semantic search using vector embeddings
* FAISS-based vector database
* Context-aware question answering
* Streamlit web interface
* Environment-based configuration
* Modular and scalable architecture

---

## Architecture

```text
PDF Documents
      │
      ▼
Text Extraction
      │
      ▼
Document Chunking
      │
      ▼
Embeddings Generation
      │
      ▼
FAISS Vector Store
      │
      ▼
Retriever
      │
      ▼
Gemini 2.5 Flash
      │
      ▼
Answer Generation
```

---

## Tech Stack

### Backend

* Python 3.11
* LangChain
* FAISS

### Embeddings

* HuggingFace Sentence Transformers
* all-MiniLM-L6-v2

### LLM

* Google Gemini 2.5 Flash

### Frontend

* Streamlit

### Utilities

* PyPDF
* Python Dotenv

---

## Project Structure

```text
multi_pdf_rag_assistant/
│
├── app/
│   ├── api/
│   │   └── main.py
│   └── streamlit_app.py
│
├── src/
│   ├── config.py
│   ├── pdf_loader.py
│   ├── vector_store.py
│   └── rag_chain.py
│
├── screenshots/
├── vectorstore/
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Sharathchandra234/multi-pdf-rag-assistant.git
cd multi-pdf-rag-assistant
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file:

```env
GOOGLE_API_KEY=your_api_key_here
```

---

## Running the Application

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

---

## Screenshots

### Home Page

![Home Page](screenshots/home_page.png)

### PDF Upload

![PDF Upload](screenshots/pdf_upload.png)

### Question Answering

![Question Answering](screenshots/rag_answer.png)

---

## Example Workflow

1. Upload one or more PDF documents
2. Process documents
3. Generate vector embeddings
4. Store embeddings in FAISS
5. Ask questions in natural language
6. Receive document-grounded responses

---

## Key Learning Outcomes

* Retrieval-Augmented Generation (RAG)
* Vector Databases
* Semantic Search
* Large Language Model Integration
* Prompt Engineering
* Document Intelligence Systems
* End-to-End AI Application Development

---

## Future Enhancements

* Multi-user authentication
* Chat history persistence
* Hybrid search (keyword + semantic)
* PostgreSQL integration
* Docker deployment
* Cloud deployment on GCP
* Agentic workflows using LangGraph

---

## Resume Highlights

* Built an end-to-end Retrieval-Augmented Generation (RAG) system for querying multiple PDF documents.
* Implemented semantic retrieval using FAISS and sentence-transformer embeddings.
* Integrated Google Gemini 2.5 Flash for context-aware answer generation.
* Developed an interactive Streamlit interface for document upload, indexing, and conversational search.

---

## Author

**M Sharath Chandra**

GitHub: https://github.com/Sharathchandra234

"""
Configuration Module for Multi-PDF RAG Assistant.

This module handles loading configuration from environment variables and provides
default values for various components of the RAG system.
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for the Multi-PDF RAG Assistant."""

    # Google API Configuration
    GOOGLE_API_KEY: Optional[str] = os.getenv("GOOGLE_API_KEY")

    # Model Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "2048"))
    LLM_TOP_P: float = float(os.getenv("LLM_TOP_P", "0.95"))
    LLM_TOP_K: int = int(os.getenv("LLM_TOP_K", "40"))

    # Vector Store Configuration
    VECTOR_STORE_PATH: str = os.getenv("VECTOR_STORE_PATH", "./vectorstore")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Retrieval Configuration
    RETRIEVER_K: int = int(os.getenv("RETRIEVER_K", "4"))

    # File Processing Configuration
    PDF_DIRECTORY: str = os.getenv("PDF_DIRECTORY", "./data")

    # Application Configuration
    DEBUG: bool = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> bool:
        """
        Validate the configuration.

        Returns:
            bool: True if configuration is valid, False otherwise.
        """
        if not cls.GOOGLE_API_KEY:
            print("Warning: GOOGLE_API_KEY is not set. Please set it in your .env file.")
            return False

        # Create necessary directories
        os.makedirs(cls.VECTOR_STORE_PATH, exist_ok=True)
        os.makedirs(cls.PDF_DIRECTORY, exist_ok=True)

        return True

    @classmethod
    def get_google_api_key(cls) -> Optional[str]:
        """
        Get the Google API key from environment variables.

        Returns:
            Optional[str]: The Google API key or None if not set.
        """
        return cls.GOOGLE_API_KEY

    @classmethod
    def is_valid(cls) -> bool:
        """
        Check if the configuration is valid.

        Returns:
            bool: True if configuration is valid, False otherwise.
        """
        return cls.validate()


# Create a global config instance
config = Config()
"""Central configuration: loads .env and builds the chat model / embeddings.

Switch providers with LLM_PROVIDER in your .env:
  - "openai" (default): needs OPENAI_API_KEY.
  - "local": HuggingFace embeddings + a local Ollama chat model (no API key).

Every chapter script imports get_llm() / get_embeddings() from here so you can
swap the whole stack in one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load the .env sitting next to the code/ folder.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass
class Settings:
    provider: str = os.getenv("LLM_PROVIDER", "openai").lower()
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    openai_embed_model: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    hf_embed_model: str = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


settings = Settings()


def get_llm(temperature: float = 0.0):
    """Return a chat model based on LLM_PROVIDER."""
    if settings.provider == "local":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, temperature=temperature)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.openai_chat_model, temperature=temperature)


def get_embeddings():
    """Return an embeddings model based on LLM_PROVIDER."""
    if settings.provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.hf_embed_model)

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.openai_embed_model)

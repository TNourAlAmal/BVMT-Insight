"""Dépendances FastAPI (Depends) : les objets lourds sont créés une fois dans le lifespan et
rangés dans app.state ; les routes les reçoivent par injection (remplaçables dans les tests)."""
from fastapi import Request

from app.core.config import Settings
from app.db.session import Database, get_db
from app.services.chat_service import ChatService
from app.services.llm import LLMStreamer
from app.services.rag_async import AsyncRAGService

__all__ = ["get_chat_service", "get_db", "get_engine", "get_llm", "get_settings_dep"]


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> AsyncRAGService:
    return request.app.state.rag


def get_llm(request: Request) -> LLMStreamer:
    return request.app.state.llm


def get_database(request: Request) -> Database:
    return request.app.state.db


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service

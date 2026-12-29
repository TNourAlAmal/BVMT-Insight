"""Accès PostgreSQL asynchrone : moteur SQLAlchemy 2.0 (asyncpg) et sessions par requête."""
from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Database:
    """Un moteur (pool de connexions) pour toute l'application, créé dans le lifespan."""

    def __init__(self, url: str, echo: bool = False):
        kwargs: dict = {"echo": echo, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs = {"echo": echo}  # tests : SQLite en mémoire, pas de pool réseau
        self.engine: AsyncEngine = create_async_engine(url, **kwargs)
        self.sessionmaker: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

    async def create_all(self) -> None:
        from app.models import chat  # noqa: F401  (enregistre les tables sur Base.metadata)

        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def ping(self) -> None:
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def dispose(self) -> None:
        await self.engine.dispose()


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    """Dépendance FastAPI : la session est fermée (connexion rendue au pool) en sortie."""
    async with request.app.state.db.sessionmaker() as session:
        yield session

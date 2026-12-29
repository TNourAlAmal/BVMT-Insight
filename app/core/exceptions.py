"""Handlers globaux : toutes les erreurs ont le même format JSON, sans détail interne en 500.

{"error": {"code": "...", "message": "...", "details": [...] | null}, "request_id": "..."}
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

HTTP_CODES = {400: "bad_request", 404: "not_found", 405: "method_not_allowed",
              409: "conflict", 503: "service_unavailable"}


def request_id_of(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def error_response(request: Request, status: int, code: str, message: str,
                   details: list[dict[str, Any]] | None = None,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "details": details},
            "request_id": request_id_of(request)}
    return JSONResponse(status_code=status, content=jsonable_encoder(body), headers=headers)


async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # On ne garde que loc/msg/type : `input` et `ctx` peuvent contenir des objets non sérialisables
    details = [{"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
               for e in exc.errors()]
    return error_response(request, 422, "validation_error", "Requête invalide.", details)


async def http_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Erreur HTTP."
    return error_response(request, exc.status_code, HTTP_CODES.get(exc.status_code, "http_error"),
                          message, headers=getattr(exc, "headers", None))


async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    # Ce handler s'exécute hors du middleware X-Request-ID : on remet l'en-tête nous-mêmes.
    rid = request_id_of(request)
    logger.error("Erreur non gérée [%s] %s %s", rid, request.method, request.url.path,
                 exc_info=exc)
    return error_response(request, 500, "internal_error", "Erreur interne du serveur.",
                          headers={"X-Request-ID": rid} if rid else None)


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, validation_handler)
    app.add_exception_handler(StarletteHTTPException, http_handler)
    app.add_exception_handler(Exception, unhandled_handler)

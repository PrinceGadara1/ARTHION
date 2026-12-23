"""
src/api/errors.py

Uniform JSON error responses ``{"error": str, "code": int}`` and domain exceptions
for the ARTHION FastAPI service.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.utils.logger import get_logger

logger = get_logger(__name__)


class StockNotFound(StarletteHTTPException):
    """Raised when a requested ticker is not in the supported NIFTY 50 universe."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(status_code=404, detail=f"Stock {symbol} not found")


def _error_response(
    code: int,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(status_code=code, content={"error": message, "code": code}, headers=headers)


def _format_validation_errors(exc: RequestValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()) if item != "__root__")
        msg = str(err.get("msg", "Invalid input"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) if parts else "Request validation failed"


async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Handle FastAPI/Starlette HTTPException (including StockNotFound and 404 routes)."""
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return _error_response(exc.status_code, detail, headers=getattr(exc, "headers", None))


async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Handle Pydantic / FastAPI 422 validation errors with a readable summary string."""
    return _error_response(422, _format_validation_errors(exc))


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected server errors and return a generic 500 JSON body without traces."""
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return _error_response(500, "Internal server error")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all global exception handlers to a FastAPI application."""
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

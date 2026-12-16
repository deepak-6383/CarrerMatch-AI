"""Translate service-layer exceptions into consistent HTTP error responses."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    AppError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.services.llm.exceptions import (
    LLMError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)

logger = logging.getLogger(__name__)

# Client-facing messages are generic on purpose: internal URLs and raw
# upstream errors stay in the server logs, not in API responses.
_LLM_ERROR_MAP: dict[type[LLMError], tuple[int, str]] = {
    LLMUnavailableError: (status.HTTP_503_SERVICE_UNAVAILABLE, "The AI model service is unavailable."),
    LLMModelNotFoundError: (status.HTTP_503_SERVICE_UNAVAILABLE, "The configured AI model is not installed."),
    LLMTimeoutError: (status.HTTP_504_GATEWAY_TIMEOUT, "The AI model took too long to respond."),
    LLMResponseError: (status.HTTP_502_BAD_GATEWAY, "The AI model returned an invalid response."),
}

_APP_ERROR_STATUS: dict[type[AppError], int] = {
    NotFoundError: status.HTTP_404_NOT_FOUND,
    ConflictError: status.HTTP_409_CONFLICT,
    InvalidInputError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    PayloadTooLargeError: status.HTTP_413_CONTENT_TOO_LARGE,
    UnsupportedMediaTypeError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
}


async def _handle_llm_error(request: Request, exc: Exception) -> JSONResponse:
    status_code, message = _LLM_ERROR_MAP.get(
        type(exc), (status.HTTP_500_INTERNAL_SERVER_ERROR, "Unexpected AI model error.")
    )
    logger.warning("LLM error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=status_code, content={"detail": message})


async def _handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    status_code = _APP_ERROR_STATUS.get(type(exc), status.HTTP_400_BAD_REQUEST)
    logger.info("%s on %s %s: %s", type(exc).__name__, request.method, request.url.path, exc.message)
    return JSONResponse(status_code=status_code, content={"detail": exc.message})


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(LLMError, _handle_llm_error)
    app.add_exception_handler(AppError, _handle_app_error)

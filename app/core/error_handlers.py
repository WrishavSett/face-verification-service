"""Exception handlers that return every error as a uniform JSON body."""

from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import AppError, ReferenceImageError
from app.core.logger import get_logger
from app.models.responses import ErrorResponse

logger = get_logger(__name__)


def _error_response(
    status_code: int,
    error: str,
    detail: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON response in the `ErrorResponse` format.

    Args:
        status_code: HTTP status code of the response.
        error: Machine-readable error code.
        detail: Human-readable explanation of the error.
        headers: Optional extra response headers.

    Returns:
        The JSON error response.
    """
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(error=error, detail=detail).model_dump(),
        headers=headers,
    )


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Log an application error and convert it to its JSON error response.

    Reference photo errors are logged at ERROR because they point to bad
    stored data; all other application errors are logged at WARNING.

    Args:
        request: The request that raised the error.
        exc: The application error.

    Returns:
        JSON response with the error's status code and error code.
    """
    log = logger.error if isinstance(exc, ReferenceImageError) else logger.warning
    log("%s %s -> %d %s: %s", request.method, request.url.path, exc.status_code, exc.error_code, exc)
    return _error_response(exc.status_code, exc.error_code, str(exc))


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Convert an HTTP exception, such as an unknown route, to a JSON error response.

    Args:
        request: The request that raised the exception.
        exc: The HTTP exception.

    Returns:
        JSON response named after the HTTP status, e.g. "NOT_FOUND".
    """
    return _error_response(exc.status_code, HTTPStatus(exc.status_code).name, exc.detail, exc.headers)


async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Log a request validation failure and return it as a 400 error.

    Args:
        request: The request that failed validation.
        exc: The validation error listing each invalid field.

    Returns:
        JSON response with error code "INVALID_REQUEST".
    """
    detail = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in exc.errors())
    logger.warning("%s %s -> 400 INVALID_REQUEST: %s", request.method, request.url.path, detail)
    return _error_response(400, "INVALID_REQUEST", detail)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log an unexpected exception with its traceback and return a generic 500 error.

    Args:
        request: The request that raised the exception.
        exc: The unexpected exception.

    Returns:
        JSON response with error code "INTERNAL_SERVER_ERROR".
    """
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return _error_response(500, "INTERNAL_SERVER_ERROR", "An unexpected error occurred")


def register_error_handlers(app: FastAPI) -> None:
    """Register all exception handlers on the application.

    Args:
        app: The FastAPI application.
    """
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, request_validation_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

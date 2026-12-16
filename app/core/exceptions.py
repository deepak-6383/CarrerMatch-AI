"""Application-level errors raised by services and translated to HTTP by the API layer.

Messages passed to these exceptions are shown to API clients, so they must be
written for end users and must never contain internal details.
"""


class AppError(Exception):
    """Base class for expected, user-facing application errors."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    """The requested resource does not exist (or does not belong to the user)."""


class ConflictError(AppError):
    """The request conflicts with the current state (duplicate, operation in progress)."""


class InvalidInputError(AppError):
    """The input is well-formed but cannot be processed (e.g. corrupt or scanned PDF)."""


class PayloadTooLargeError(AppError):
    """The uploaded content exceeds the configured size limit."""


class UnsupportedMediaTypeError(AppError):
    """The uploaded file type is not supported."""

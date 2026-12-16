"""Central logging setup so every module logs in the same format."""

import logging
from logging.config import dictConfig

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger. Call once at application startup."""
    dictConfig(
        {
            "version": 1,
            # Keep uvicorn's own loggers working.
            "disable_existing_loggers": False,
            "formatters": {"default": {"format": LOG_FORMAT}},
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                },
            },
            "root": {"level": level, "handlers": ["console"]},
            # The HTTP client logs every request at INFO; our OllamaClient already logs what matters.
            "loggers": {"httpx2": {"level": "WARNING"}, "httpcore": {"level": "WARNING"}},
        }
    )
    logging.getLogger(__name__).debug("Logging configured at level %s", level)

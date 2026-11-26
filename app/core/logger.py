"""Centralised logging configuration for the service.

Importing this module applies the logging configuration once. Other modules
get their loggers from `get_logger` instead of configuring logging themselves.
"""

import logging
import logging.config

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["console"],
    },
}

logging.config.dictConfig(LOGGING_CONFIG)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that uses the service's logging configuration.

    Args:
        name: Logger name, normally the calling module's `__name__`.

    Returns:
        The named logger.
    """
    return logging.getLogger(name)

from __future__ import annotations

import logging
import sys


PACKAGE_LOGGER_NAME = "junior_vocab_agent"


def configure_logging(level: str = "info") -> None:
    """Configure console logging for the demo and package modules."""
    normalized_level = level.strip().upper()
    log_level = getattr(logging, normalized_level, None)
    if not isinstance(log_level, int):
        raise ValueError(f"Unsupported log level: {level!r}. Expected debug/info/warning/error.")

    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(log_level)
    logger.propagate = False

    handler = _get_or_create_console_handler(logger)
    handler.setLevel(log_level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def _get_or_create_console_handler(logger: logging.Logger) -> logging.Handler:
    for handler in logger.handlers:
        if getattr(handler, "_junior_vocab_console", False):
            return handler

    handler = logging.StreamHandler(sys.stdout)
    handler._junior_vocab_console = True  # type: ignore[attr-defined]
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    return handler

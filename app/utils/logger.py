"""
Structured logging utility for the autonomous agent.

Provides consistent, timestamped logging across all modules.
Includes execution timing for performance tracking during demos.
"""

import logging
import sys
import time
from functools import wraps
from typing import Any


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Create a configured logger with consistent formatting.

    Args:
        name: Logger name (usually __name__ of the calling module)
        level: Logging level string (DEBUG, INFO, WARNING, ERROR)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if logger already configured
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console handler with readable format
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


def log_execution_time(logger: logging.Logger):
    """
    Decorator that logs the execution time of async functions.

    Useful for tracking how long each agent phase takes.
    Example output: "Phase PLAN completed in 0.34s"
    """

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start = time.perf_counter()
            logger.info(f"Starting: {func.__name__}")

            try:
                result = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                logger.info(
                    f"Completed: {func.__name__} in {elapsed:.2f}s"
                )
                return result
            except Exception as e:
                elapsed = time.perf_counter() - start
                logger.error(
                    f"Failed: {func.__name__} after {elapsed:.2f}s — {e}"
                )
                raise

        return wrapper

    return decorator

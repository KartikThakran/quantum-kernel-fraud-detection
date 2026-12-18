"""Structured logging configuration for Q-FraudX."""

from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a consistently formatted console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, os.getenv("QFRAUDX_LOG_LEVEL", level).upper(), logging.INFO))
    return logger

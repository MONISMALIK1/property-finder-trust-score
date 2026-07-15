"""
trustscore.logging
==================
One place to configure logging. Production code emits structured log lines to
stderr (timestamp, level, logger, message) instead of scattering ``print()`` —
so logs can be collected, filtered and correlated by the platform.

Call ``configure_logging()`` once at process start (the CLI, the API and the
dashboard all do). Library modules just call ``get_logger(__name__-ish)``.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    from .config import get_settings

    lvl = (level or get_settings().log_level).upper()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root = logging.getLogger("trustscore")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(lvl)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """A namespaced child logger, e.g. get_logger("signals") -> trustscore.signals."""
    return logging.getLogger(f"trustscore.{name}")

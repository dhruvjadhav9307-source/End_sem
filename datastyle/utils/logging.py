"""Lightweight logger that prints to stdout and appends to a run-log file.

Kept dependency-free so we can also emit records before TensorBoard is imported.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


class Logger:
    """Wraps ``logging.Logger`` with a friendly one-liner ``info`` shortcut."""

    def __init__(self, name: str, log_dir: str | Path | None = None) -> None:
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        if self._logger.handlers:
            return  # already configured (avoid duplicate handlers on reruns)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                datefmt="%H:%M:%S")
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(fmt)
        self._logger.addHandler(stream)
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / f"{name}.log")
            file_handler.setFormatter(fmt)
            self._logger.addHandler(file_handler)

    def info(self, msg: str) -> None:
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        self._logger.error(msg)


def get_logger(name: str, log_dir: str | Path | None = None) -> Logger:
    return Logger(name, log_dir)

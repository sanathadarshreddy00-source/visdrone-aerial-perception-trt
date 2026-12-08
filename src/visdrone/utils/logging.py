"""Logging and experiment metadata utilities."""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from visdrone.utils import paths


def setup_logger(
    name: str,
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """Set up a logger with file and optional console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []

    if not log_dir or str(log_dir) == "logs":
        log_dir_path = paths.LOGS
    else:
        log_dir_path = paths.resolve_config_path(log_dir)

    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    if console:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    return logger


def get_git_commit_hash(repo_root: Path | None = None) -> str:
    """Return the current short git commit SHA or ``'unknown'`` if unavailable."""
    cwd = str(repo_root or paths.PROJECT_ROOT)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def save_experiment_config(
    config: dict[Any, Any],
    save_dir: str | Path,
    filename: str = "experiment_config.json",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save experiment configuration and metadata JSON for reproducibility."""
    save_path = Path(save_dir) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit_hash(),
        "config": config,
    }
    if metadata:
        payload["metadata"] = metadata

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Config saved to {save_path}")
    return save_path

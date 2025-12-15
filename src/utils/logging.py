"""
Logging utilities using Loguru.
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from loguru import logger


def setup_logging(
    log_dir: Optional[str] = None,
    experiment_name: Optional[str] = None,
    level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "1 week",
) -> None:
    """
    Setup loguru logging with file and console handlers.

    Args:
        log_dir: Directory for log files
        experiment_name: Name of the experiment for log file naming
        level: Logging level
        rotation: Log file rotation size
        retention: Log file retention period
    """
    # Remove default handler
    logger.remove()

    # Console handler with rich formatting
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        level=level,
        colorize=True,
    )

    # File handler if log_dir is provided
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = experiment_name or "sparse_vit"
        log_file = log_path / f"{exp_name}_{timestamp}.log"

        logger.add(
            log_file,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | "
                "{level: <8} | "
                "{name}:{function}:{line} | "
                "{message}"
            ),
            level=level,
            rotation=rotation,
            retention=retention,
            compression="zip",
        )

        logger.info(f"Logging to file: {log_file}")


def get_logger(name: str = "sparse_vit"):
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logger.bind(name=name)


class LoggerCallback:
    """Callback for logging training progress."""

    def __init__(self, log_every_n_steps: int = 50):
        self.log_every_n_steps = log_every_n_steps
        self.logger = get_logger("training")

    def log_metrics(self, metrics: dict, step: int) -> None:
        """Log metrics to loguru."""
        if step % self.log_every_n_steps == 0:
            metrics_str = " | ".join(
                f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                for k, v in metrics.items()
            )
            self.logger.info(f"Step {step} | {metrics_str}")

    def log_epoch(self, epoch: int, metrics: dict) -> None:
        """Log epoch summary."""
        metrics_str = " | ".join(
            f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
            for k, v in metrics.items()
        )
        self.logger.info(f"Epoch {epoch} completed | {metrics_str}")

    def log_sparsity(self, sparsity_info: dict) -> None:
        """Log sparsity information."""
        self.logger.info(
            f"Sparsity - "
            f"Weight L0: {sparsity_info.get('weight_l0', 0):.4f} | "
            f"Actual Sparsity: {sparsity_info.get('actual_sparsity', 0):.2%} | "
            f"Non-zero params: {sparsity_info.get('nonzero_params', 0):,}"
        )

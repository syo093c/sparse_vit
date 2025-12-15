"""
PyTorch Lightning Module for Sparse ViT training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Dict, Any, Optional, Tuple
import math

from ..models.sparse_vit import SparseViT
from .scheduler import L0AnnealScheduler, SharkfinLRScheduler
from ..utils.logging import get_logger
import torchmetrics


class SparseViTLightningModule(pl.LightningModule):
    """
    PyTorch Lightning Module for training Sparse ViT.

    Handles:
    - L0 annealing during training
    - Learning rate scheduling with L0-based scaling
    - Sparsity metrics logging
    - TensorBoard visualization

    Args:
        model: SparseViT model instance
        learning_rate: Base learning rate
        weight_decay: Weight decay for AdamW
        betas: Adam beta parameters
        eps: Adam epsilon
        warmup_epochs: Number of warmup epochs
        max_epochs: Maximum training epochs
        target_l0: Target L0 fraction
        l0_anneal_frac: Fraction of training to anneal L0
        log_sparsity_every_n_steps: How often to log sparsity
    """

    def __init__(
        self,
        model: SparseViT,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 0.1,
        warmup_epochs: int = 5,
        max_epochs: int = 100,
        target_l0: float = 0.01,
        l0_anneal_frac: float = 0.5,
        log_sparsity_every_n_steps: int = 100,
        gradient_clip_val: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.target_l0 = target_l0
        self.l0_anneal_frac = l0_anneal_frac
        self.log_sparsity_every_n_steps = log_sparsity_every_n_steps
        self.gradient_clip_val = gradient_clip_val

        # Will be initialized in setup
        self.l0_scheduler: Optional[L0AnnealScheduler] = None
        self.lr_scheduler_helper: Optional[SharkfinLRScheduler] = None

        # Logger
        self.logger_helper = get_logger("training")

        # For tracking
        self.train_acc = torchmetrics.Accuracy(task="multiclass", num_classes=model.num_classes)
        self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=model.num_classes)

    def setup(self, stage: str):
        """Setup schedulers based on trainer info."""
        if stage == "fit":
            # Estimate total steps
            if self.trainer.max_steps > 0:
                total_steps = self.trainer.max_steps
            else:
                # Estimate from epochs and dataloader
                try:
                    steps_per_epoch = len(self.trainer.datamodule.train_dataloader())
                except:
                    steps_per_epoch = 390  # Default for CIFAR-10 with batch_size=128
                total_steps = self.max_epochs * steps_per_epoch

            warmup_steps = self.warmup_epochs * (total_steps // self.max_epochs)

            # Initialize L0 scheduler
            self.l0_scheduler = L0AnnealScheduler(
                target_l0=self.target_l0,
                total_steps=total_steps,
                anneal_frac=self.l0_anneal_frac,
                warmup_steps=warmup_steps,
            )

            # Initialize LR scheduler helper
            self.lr_scheduler_helper = SharkfinLRScheduler(
                base_lr=self.learning_rate,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                min_lr=1e-6,
                l0_scheduler=self.l0_scheduler,
            )

            self.logger_helper.info(
                f"Training setup: total_steps={total_steps}, "
                f"warmup_steps={warmup_steps}, target_l0={self.target_l0}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)

    def _update_l0(self):
        """Update L0 fraction based on current step."""
        if self.l0_scheduler is not None:
            l0_frac = self.l0_scheduler.get_l0_frac(self.global_step)
            self.model.update_l0(l0_frac)
            return l0_frac
        return 1.0

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        x, y = batch

        # Update L0 fraction
        l0_frac = self._update_l0()

        # Forward pass
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        # Compute accuracy
        preds = logits.argmax(dim=-1)
        acc = (preds == y).float().mean()

        # Log metrics
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/l0_frac", l0_frac, on_step=True, on_epoch=False)

        # Log sparsity periodically
        if self.global_step % self.log_sparsity_every_n_steps == 0:
            self._log_sparsity_metrics()

        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, y = batch

        # Forward pass
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        # Compute accuracy
        preds = logits.argmax(dim=-1)
        acc = (preds == y).float().mean()

        # Log metrics
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", acc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Test step."""
        x, y = batch

        # Forward pass
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        # Compute accuracy
        preds = logits.argmax(dim=-1)
        acc = (preds == y).float().mean()

        # Log metrics
        self.log("test/loss", loss)
        self.log("test/acc", acc)

        return loss

    def _log_sparsity_metrics(self):
        """Log detailed sparsity metrics."""
        stats = self.model.get_sparsity_stats()

        self.log("sparsity/current_l0_frac", stats["current_l0_frac"])
        self.log("sparsity/actual_sparsity", stats["actual_sparsity"])
        self.log("sparsity/total_params", float(stats["total_params"]))
        self.log("sparsity/nonzero_params", float(stats["total_nonzero"]))

        # Log per-layer sparsity for first few blocks
        for i, block_stats in enumerate(stats["blocks"][:3]):
            self.log(f"sparsity/block_{i}_attn", 1.0 - block_stats["attn"]["total_nonzero"] / max(1, block_stats["attn"]["total_params"]))
            self.log(f"sparsity/block_{i}_mlp", 1.0 - block_stats["mlp"]["total_nonzero"] / max(1, block_stats["mlp"]["total_params"]))

    def configure_optimizers(self):
        """Configure optimizer and lr scheduler."""
        # AdamW with paper's hyperparameters
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            betas=self.betas,
            weight_decay=self.weight_decay,
            eps=self.eps,
        )

        # Custom LR scheduler using Lambda
        def lr_lambda(step):
            if self.lr_scheduler_helper is not None:
                return self.lr_scheduler_helper.get_lr(step) / self.learning_rate
            return 1.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def on_train_epoch_end(self):
        """Log epoch-level metrics."""
        stats = self.model.get_sparsity_stats()

        self.logger_helper.info(
            f"Epoch {self.current_epoch} | "
            f"L0: {stats['current_l0_frac']:.4f} | "
            f"Sparsity: {stats['actual_sparsity']:.2%} | "
            f"NonZero: {stats['total_nonzero']:,}/{stats['total_params']:,}"
        )

    def on_before_optimizer_step(self, optimizer):
        """Apply gradient clipping."""
        if self.gradient_clip_val > 0:
            # Compute gradient norm for logging
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                self.gradient_clip_val,
            )
            self.log("train/grad_norm", grad_norm, on_step=True, on_epoch=False)

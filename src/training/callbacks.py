"""
Custom callbacks for Sparse ViT training.
"""

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Dict, Any
import io
from PIL import Image


class SparsityLoggerCallback(Callback):
    """
    Callback to log sparsity metrics during training.

    Logs:
    - Weight sparsity per layer
    - Activation sparsity (if measurable)
    - L0 annealing progress
    """

    def __init__(self, log_every_n_steps: int = 100):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ):
        """Log sparsity metrics periodically."""
        if trainer.global_step % self.log_every_n_steps == 0:
            stats = pl_module.model.get_sparsity_stats()

            # Log summary metrics
            trainer.logger.log_metrics({
                "sparsity/weight_sparsity": stats["actual_sparsity"],
                "sparsity/nonzero_ratio": 1.0 - stats["actual_sparsity"],
            }, step=trainer.global_step)


class SparsityVisualizationCallback(Callback):
    """
    Callback to visualize sparsity patterns in TensorBoard.

    Creates visualizations:
    - Weight distribution histograms
    - Sparsity heatmaps per layer
    - Attention pattern visualizations
    """

    def __init__(
        self,
        log_every_n_epochs: int = 5,
        num_attention_samples: int = 4,
    ):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.num_attention_samples = num_attention_samples

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Create visualizations at epoch end."""
        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return

        # Get tensorboard logger
        tb_logger = None
        for logger in trainer.loggers:
            if hasattr(logger, "experiment"):
                tb_logger = logger.experiment
                break

        if tb_logger is None:
            return

        # Visualize weight distributions
        self._log_weight_distributions(tb_logger, pl_module, trainer.global_step)

        # Visualize sparsity heatmap
        self._log_sparsity_heatmap(tb_logger, pl_module, trainer.global_step)

    def _log_weight_distributions(
        self,
        tb_logger,
        pl_module: pl.LightningModule,
        global_step: int,
    ):
        """Log weight distribution histograms."""
        model = pl_module.model

        # Collect weights from different layers
        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                weight = module.weight.detach().cpu()

                # Get sparse weight if applicable
                if hasattr(module, "get_sparse_weight"):
                    sparse_weight = module.get_sparse_weight(module.weight).detach().cpu()
                    nonzero_weights = sparse_weight[sparse_weight != 0]
                    if len(nonzero_weights) > 0:
                        tb_logger.add_histogram(
                            f"weights/{name}_nonzero",
                            nonzero_weights,
                            global_step,
                        )
                else:
                    tb_logger.add_histogram(
                        f"weights/{name}",
                        weight.flatten(),
                        global_step,
                    )

    def _log_sparsity_heatmap(
        self,
        tb_logger,
        pl_module: pl.LightningModule,
        global_step: int,
    ):
        """Log sparsity pattern heatmap."""
        model = pl_module.model
        stats = model.get_sparsity_stats()

        # Create sparsity per block visualization
        block_sparsities = []
        for block_stats in stats["blocks"]:
            attn_sparsity = 1.0 - block_stats["attn"]["total_nonzero"] / max(1, block_stats["attn"]["total_params"])
            mlp_sparsity = 1.0 - block_stats["mlp"]["total_nonzero"] / max(1, block_stats["mlp"]["total_params"])
            block_sparsities.append([attn_sparsity, mlp_sparsity])

        # Create heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        data = np.array(block_sparsities)
        im = ax.imshow(data.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

        ax.set_xlabel("Block Index")
        ax.set_ylabel("Component")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Attention", "MLP"])
        ax.set_title(f"Sparsity per Block (Epoch {pl_module.current_epoch})")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Sparsity")

        # Add text annotations
        for i in range(len(block_sparsities)):
            for j in range(2):
                text = ax.text(i, j, f"{data[i, j]:.2%}",
                              ha="center", va="center", color="black", fontsize=8)

        plt.tight_layout()

        # Convert to image for tensorboard
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        image = Image.open(buf)
        image_np = np.array(image)
        plt.close(fig)

        # Log to tensorboard
        tb_logger.add_image(
            "sparsity/block_sparsity_heatmap",
            image_np,
            global_step,
            dataformats="HWC",
        )


class AttentionVisualizationCallback(Callback):
    """
    Callback to visualize attention patterns.

    Creates attention heatmaps for sample images.
    """

    def __init__(
        self,
        log_every_n_epochs: int = 10,
        num_samples: int = 4,
    ):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.num_samples = num_samples
        self.sample_batch: Optional[torch.Tensor] = None

    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Store a sample batch for visualization."""
        if batch_idx == 0 and self.sample_batch is None:
            x, y = batch
            self.sample_batch = (x[:self.num_samples].clone(), y[:self.num_samples].clone())

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Visualize attention patterns."""
        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return

        if self.sample_batch is None:
            return

        # Get tensorboard logger
        tb_logger = None
        for logger in trainer.loggers:
            if hasattr(logger, "experiment"):
                tb_logger = logger.experiment
                break

        if tb_logger is None:
            return

        # Get attention weights (would need hooks in actual implementation)
        # For now, just log sample images with predictions
        x, y = self.sample_batch
        x = x.to(pl_module.device)

        with torch.no_grad():
            logits = pl_module(x)
            preds = logits.argmax(dim=-1)

        # Create visualization
        fig, axes = plt.subplots(1, self.num_samples, figsize=(4 * self.num_samples, 4))
        if self.num_samples == 1:
            axes = [axes]

        # Denormalize images
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(x.device)
        x_denorm = x * std + mean
        x_denorm = x_denorm.clamp(0, 1)

        class_names = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"
        ]

        for i, ax in enumerate(axes):
            img = x_denorm[i].cpu().permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_title(f"True: {class_names[y[i]]}\nPred: {class_names[preds[i]]}")
            ax.axis("off")

        plt.tight_layout()

        # Convert to image for tensorboard
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        image = Image.open(buf)
        image_np = np.array(image)
        plt.close(fig)

        tb_logger.add_image(
            "samples/predictions",
            image_np,
            trainer.global_step,
            dataformats="HWC",
        )


class L0ProgressCallback(Callback):
    """
    Callback to log L0 annealing progress.
    """

    def __init__(self, log_every_n_steps: int = 50):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ):
        """Log L0 progress."""
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        if pl_module.l0_scheduler is not None:
            l0_frac = pl_module.l0_scheduler.get_l0_frac(trainer.global_step)
            target_l0 = pl_module.l0_scheduler.target_l0

            # Log progress towards target
            progress = (1.0 - l0_frac) / (1.0 - target_l0) if target_l0 < 1.0 else 0.0
            progress = min(1.0, progress)

            trainer.logger.log_metrics({
                "l0/current_l0_frac": l0_frac,
                "l0/target_l0_frac": target_l0,
                "l0/annealing_progress": progress,
            }, step=trainer.global_step)

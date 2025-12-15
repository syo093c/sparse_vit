"""
Visualization utilities for Sparse ViT.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import io
from PIL import Image


class SparsityVisualizer:
    """
    Visualizer for sparsity patterns and model analysis.

    Provides methods to visualize:
    - Weight sparsity patterns
    - Activation distributions
    - Layer-wise sparsity
    - Training progress
    """

    def __init__(self, save_dir: Optional[str] = None):
        """
        Initialize visualizer.

        Args:
            save_dir: Directory to save figures
        """
        self.save_dir = Path(save_dir) if save_dir else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        # Set style
        plt.style.use("seaborn-v0_8-whitegrid")
        sns.set_palette("husl")

    def plot_weight_distribution(
        self,
        model: torch.nn.Module,
        layer_names: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """
        Plot weight distribution for each layer.

        Args:
            model: Model to analyze
            layer_names: Specific layers to plot (None for all)
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()

        weights_list = []
        names_list = []

        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                if layer_names is None or any(ln in name for ln in layer_names):
                    weight = module.weight.detach().cpu().flatten().numpy()
                    weights_list.append(weight)
                    names_list.append(name)

        # Plot histograms for first 4 layers
        for i, ax in enumerate(axes):
            if i < len(weights_list):
                # Get sparse weights
                nonzero_mask = weights_list[i] != 0
                nonzero_weights = weights_list[i][nonzero_mask]

                ax.hist(nonzero_weights, bins=50, alpha=0.7, edgecolor="black")
                ax.set_title(f"{names_list[i][:30]}...\n({len(nonzero_weights)}/{len(weights_list[i])} non-zero)")
                ax.set_xlabel("Weight Value")
                ax.set_ylabel("Count")
            else:
                ax.axis("off")

        plt.suptitle("Weight Distributions (Non-zero weights only)")
        plt.tight_layout()

        if self.save_dir:
            fig.savefig(self.save_dir / "weight_distribution.png", dpi=150)

        return fig

    def plot_sparsity_per_layer(
        self,
        model: torch.nn.Module,
        figsize: Tuple[int, int] = (14, 6),
    ) -> plt.Figure:
        """
        Plot sparsity percentage per layer.

        Args:
            model: Model to analyze
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        layer_names = []
        sparsities = []
        total_params_list = []

        for name, module in model.named_modules():
            if hasattr(module, "weight") and module.weight is not None:
                weight = module.weight.detach().cpu()

                # Get sparse weight if applicable
                if hasattr(module, "get_sparse_weight"):
                    sparse_weight = module.get_sparse_weight(module.weight).detach().cpu()
                else:
                    sparse_weight = weight

                total = weight.numel()
                nonzero = (sparse_weight != 0).sum().item()
                sparsity = 1.0 - (nonzero / total)

                layer_names.append(name.split(".")[-1][:15])
                sparsities.append(sparsity * 100)
                total_params_list.append(total)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Sparsity bar chart
        colors = plt.cm.RdYlGn(np.array(sparsities) / 100)
        bars = ax1.barh(range(len(sparsities)), sparsities, color=colors)
        ax1.set_yticks(range(len(layer_names)))
        ax1.set_yticklabels(layer_names, fontsize=8)
        ax1.set_xlabel("Sparsity (%)")
        ax1.set_title("Sparsity per Layer")
        ax1.axvline(x=99, color="red", linestyle="--", label="99% target")
        ax1.legend()

        # Parameter count bar chart
        ax2.barh(range(len(total_params_list)), total_params_list, color="steelblue")
        ax2.set_yticks(range(len(layer_names)))
        ax2.set_yticklabels(layer_names, fontsize=8)
        ax2.set_xlabel("Total Parameters")
        ax2.set_title("Parameters per Layer")

        plt.tight_layout()

        if self.save_dir:
            fig.savefig(self.save_dir / "sparsity_per_layer.png", dpi=150)

        return fig

    def plot_training_curves(
        self,
        metrics: Dict[str, List[float]],
        figsize: Tuple[int, int] = (14, 10),
    ) -> plt.Figure:
        """
        Plot training curves.

        Args:
            metrics: Dictionary of metric names to values
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # Loss curve
        if "train_loss" in metrics:
            axes[0, 0].plot(metrics["train_loss"], label="Train", alpha=0.7)
        if "val_loss" in metrics:
            axes[0, 0].plot(metrics["val_loss"], label="Val", alpha=0.7)
        axes[0, 0].set_xlabel("Step/Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Loss Curves")
        axes[0, 0].legend()
        axes[0, 0].set_yscale("log")

        # Accuracy curve
        if "train_acc" in metrics:
            axes[0, 1].plot(metrics["train_acc"], label="Train", alpha=0.7)
        if "val_acc" in metrics:
            axes[0, 1].plot(metrics["val_acc"], label="Val", alpha=0.7)
        axes[0, 1].set_xlabel("Step/Epoch")
        axes[0, 1].set_ylabel("Accuracy")
        axes[0, 1].set_title("Accuracy Curves")
        axes[0, 1].legend()

        # L0 curve
        if "l0_frac" in metrics:
            axes[1, 0].plot(metrics["l0_frac"], color="purple", alpha=0.7)
            axes[1, 0].set_xlabel("Step")
            axes[1, 0].set_ylabel("L0 Fraction")
            axes[1, 0].set_title("L0 Annealing Progress")
            axes[1, 0].axhline(y=0.01, color="red", linestyle="--", label="Target (1%)")
            axes[1, 0].legend()

        # Sparsity curve
        if "actual_sparsity" in metrics:
            axes[1, 1].plot(metrics["actual_sparsity"], color="green", alpha=0.7)
            axes[1, 1].set_xlabel("Step")
            axes[1, 1].set_ylabel("Sparsity (%)")
            axes[1, 1].set_title("Actual Weight Sparsity")

        plt.tight_layout()

        if self.save_dir:
            fig.savefig(self.save_dir / "training_curves.png", dpi=150)

        return fig

    def plot_block_sparsity_heatmap(
        self,
        block_stats: List[Dict],
        figsize: Tuple[int, int] = (12, 4),
    ) -> plt.Figure:
        """
        Plot heatmap of sparsity per transformer block.

        Args:
            block_stats: List of block statistics from model.get_sparsity_stats()
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        # Extract sparsities
        attn_sparsities = []
        mlp_sparsities = []

        for block in block_stats:
            attn_total = block["attn"]["total_params"]
            attn_nonzero = block["attn"]["total_nonzero"]
            attn_sparsity = 1.0 - (attn_nonzero / attn_total) if attn_total > 0 else 0

            mlp_total = block["mlp"]["total_params"]
            mlp_nonzero = block["mlp"]["total_nonzero"]
            mlp_sparsity = 1.0 - (mlp_nonzero / mlp_total) if mlp_total > 0 else 0

            attn_sparsities.append(attn_sparsity)
            mlp_sparsities.append(mlp_sparsity)

        data = np.array([attn_sparsities, mlp_sparsities])

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data,
            annot=True,
            fmt=".1%",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            xticklabels=[f"Block {i}" for i in range(len(block_stats))],
            yticklabels=["Attention", "MLP"],
            ax=ax,
        )
        ax.set_title("Sparsity per Transformer Block")

        plt.tight_layout()

        if self.save_dir:
            fig.savefig(self.save_dir / "block_sparsity_heatmap.png", dpi=150)

        return fig

    def plot_l0_schedule(
        self,
        total_steps: int,
        target_l0: float = 0.01,
        anneal_frac: float = 0.5,
        figsize: Tuple[int, int] = (10, 5),
    ) -> plt.Figure:
        """
        Plot the L0 annealing schedule.

        Args:
            total_steps: Total training steps
            target_l0: Target L0 fraction
            anneal_frac: Fraction of training to anneal over
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        from ..training.scheduler import L0AnnealScheduler

        scheduler = L0AnnealScheduler(
            target_l0=target_l0,
            total_steps=total_steps,
            anneal_frac=anneal_frac,
        )

        steps = np.arange(total_steps)
        l0_values = [scheduler.get_l0_frac(s) for s in steps]
        lr_multipliers = [scheduler.get_lr_multiplier(s) for s in steps]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # L0 schedule
        ax1.plot(steps, l0_values, color="blue", linewidth=2)
        ax1.axhline(y=target_l0, color="red", linestyle="--", label=f"Target: {target_l0}")
        ax1.axvline(x=total_steps * anneal_frac, color="gray", linestyle=":", label=f"Anneal end")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("L0 Fraction (Weights to Keep)")
        ax1.set_title("L0 Annealing Schedule")
        ax1.legend()
        ax1.set_ylim(0, 1.05)

        # LR multiplier
        ax2.plot(steps, lr_multipliers, color="green", linewidth=2)
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("LR Multiplier (1/√L0)")
        ax2.set_title("Learning Rate Scaling")

        plt.tight_layout()

        if self.save_dir:
            fig.savefig(self.save_dir / "l0_schedule.png", dpi=150)

        return fig

    @staticmethod
    def fig_to_image(fig: plt.Figure) -> np.ndarray:
        """Convert matplotlib figure to numpy array."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        image = Image.open(buf)
        image_np = np.array(image)
        plt.close(fig)
        return image_np

"""
Sparse Vision Transformer implementation.

Based on: "Weight-sparse transformers have interpretable circuits"
Combines timm's ViT architecture with sparse weights and activations.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List, Dict
from loguru import logger

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

from .rms_norm import RMSNorm
from .sparse_layers import (
    SparseLinear,
    SparseConv2d,
    SparseAttention,
    SparseMLP,
    AbsTopK,
)


class SparsePatchEmbed(nn.Module):
    """
    Sparse Patch Embedding layer.

    Converts image patches to embeddings using sparse convolution.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_channels: Number of input channels
        embed_dim: Embedding dimension
        l0_frac: Fraction of weights to keep
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        l0_frac: float = 1.0,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Sparse patch projection
        self.proj = SparseConv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
            l0_frac=l0_frac,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x

    def update_l0(self, l0_frac: float):
        """Update L0 fraction."""
        self.proj.l0_frac = l0_frac


class SparseTransformerBlock(nn.Module):
    """
    Sparse Transformer Block.

    Combines sparse attention and sparse MLP with RMSNorm.

    Args:
        dim: Input dimension
        num_heads: Number of attention heads
        mlp_ratio: MLP hidden dimension ratio
        l0_frac: Fraction of weights to keep
        activation_l0: Fraction of activations to keep
        drop: Dropout rate
        attn_drop: Attention dropout rate
        use_attention_sink: Whether to use attention sinks
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: Optional[int] = None,
        mlp_ratio: float = 4.0,
        l0_frac: float = 1.0,
        activation_l0: float = 0.25,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        use_attention_sink: bool = True,
    ):
        super().__init__()

        # RMSNorm instead of LayerNorm (preserves zeros)
        self.norm1 = RMSNorm(dim)
        self.norm1_sparse = AbsTopK(keep_frac=activation_l0)

        # Sparse attention
        self.attn = SparseAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            attn_drop=attn_drop,
            proj_drop=drop,
            l0_frac=l0_frac,
            activation_l0=activation_l0,
            use_attention_sink=use_attention_sink,
        )

        # RMSNorm for MLP
        self.norm2 = RMSNorm(dim)
        self.norm2_sparse = AbsTopK(keep_frac=activation_l0)

        # Sparse MLP
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = SparseMLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            l0_frac=l0_frac,
            activation_l0=activation_l0,
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention block with residual
        normed = self.norm1(x)
        normed = self.norm1_sparse(normed)
        x = x + self.attn(normed)

        # MLP block with residual
        normed = self.norm2(x)
        normed = self.norm2_sparse(normed)
        x = x + self.mlp(normed)

        return x

    def update_l0(self, l0_frac: float):
        """Update L0 fraction for all sparse layers."""
        self.attn.update_l0(l0_frac)
        self.mlp.update_l0(l0_frac)

    def get_sparsity_stats(self) -> dict:
        """Get sparsity statistics for this block."""
        attn_stats = self.attn.get_sparsity_stats()
        mlp_stats = self.mlp.get_sparsity_stats()

        return {
            "attn": attn_stats,
            "mlp": mlp_stats,
            "total_params": attn_stats["total_params"] + mlp_stats["total_params"],
            "total_nonzero": attn_stats["total_nonzero"] + mlp_stats["total_nonzero"],
        }


class SparseViT(nn.Module):
    """
    Sparse Vision Transformer.

    A ViT model with weight sparsity (Top-K) and activation sparsity (AbsTopK).
    Uses RMSNorm instead of LayerNorm to preserve zero values.

    Args:
        img_size: Input image size
        patch_size: Patch size
        in_channels: Number of input channels
        num_classes: Number of output classes
        embed_dim: Embedding dimension
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        head_dim: Dimension per head (default: embed_dim // num_heads)
        mlp_ratio: MLP hidden dimension ratio
        l0_frac: Initial fraction of weights to keep (annealed during training)
        target_l0_frac: Target L0 fraction after annealing
        activation_l0: Fraction of activations to keep
        drop_rate: Dropout rate
        attn_drop_rate: Attention dropout rate
        use_attention_sink: Whether to use attention sinks
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        head_dim: Optional[int] = 16,  # Small head_dim for interpretability
        mlp_ratio: float = 4.0,
        l0_frac: float = 1.0,  # Start dense
        target_l0_frac: float = 0.01,  # Target 1% sparse
        activation_l0: float = 0.25,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        use_attention_sink: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.target_l0_frac = target_l0_frac
        self._current_l0_frac = l0_frac

        # Sparse Patch Embedding
        self.patch_embed = SparsePatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            l0_frac=l0_frac,
        )
        num_patches = self.patch_embed.num_patches

        # Learnable [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding (optional, paper shows neutral effect)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Sparse Transformer blocks
        self.blocks = nn.ModuleList([
            SparseTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                mlp_ratio=mlp_ratio,
                l0_frac=l0_frac,
                activation_l0=activation_l0,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                use_attention_sink=use_attention_sink,
            )
            for _ in range(depth)
        ])

        # Final normalization (RMSNorm)
        self.norm = RMSNorm(embed_dim)

        # Sparse classification head
        self.head = SparseLinear(embed_dim, num_classes, l0_frac=l0_frac)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        # Initialize positional embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Initialize linear layers
        self.apply(self._init_linear)

    def _init_linear(self, m):
        """Initialize linear layers."""
        if isinstance(m, (nn.Linear, SparseLinear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def update_l0(self, l0_frac: float):
        """
        Update L0 fraction for all sparse layers.

        Called during training to anneal from dense to sparse.

        Args:
            l0_frac: New L0 fraction
        """
        self._current_l0_frac = l0_frac

        # Update patch embedding
        self.patch_embed.update_l0(l0_frac)

        # Update all transformer blocks
        for block in self.blocks:
            block.update_l0(l0_frac)

        # Update classification head
        self.head.l0_frac = l0_frac

    @property
    def current_l0_frac(self) -> float:
        """Get current L0 fraction."""
        return self._current_l0_frac

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features without classification head."""
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)

        # Add [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.norm(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.forward_features(x)

        # Use [CLS] token for classification
        cls_token = x[:, 0]

        # Classification
        x = self.head(cls_token)

        return x

    def get_sparsity_stats(self) -> Dict:
        """
        Get comprehensive sparsity statistics for the model.

        Returns:
            Dictionary with sparsity statistics for each component
        """
        stats = {
            "current_l0_frac": self._current_l0_frac,
            "target_l0_frac": self.target_l0_frac,
            "patch_embed": self.patch_embed.proj.get_sparsity_stats(),
            "head": self.head.get_sparsity_stats(),
            "blocks": [],
        }

        total_params = 0
        total_nonzero = 0

        # Patch embedding
        pe_stats = stats["patch_embed"]
        total_params += pe_stats["total_params"]
        total_nonzero += pe_stats["nonzero_params"]

        # Blocks
        for i, block in enumerate(self.blocks):
            block_stats = block.get_sparsity_stats()
            stats["blocks"].append(block_stats)
            total_params += block_stats["total_params"]
            total_nonzero += block_stats["total_nonzero"]

        # Head
        head_stats = stats["head"]
        total_params += head_stats["total_params"]
        total_nonzero += head_stats["nonzero_params"]

        # Summary
        stats["total_params"] = total_params
        stats["total_nonzero"] = total_nonzero
        stats["actual_sparsity"] = 1.0 - (total_nonzero / total_params) if total_params > 0 else 0.0

        return stats

    def count_parameters(self) -> Tuple[int, int]:
        """
        Count total and non-zero parameters.

        Returns:
            Tuple of (total_params, nonzero_params)
        """
        stats = self.get_sparsity_stats()
        return stats["total_params"], stats["total_nonzero"]

    def load_pretrained_weights(self, timm_model_name: str = "vit_small_patch16_224"):
        """
        Load pretrained weights from timm ViT model.

        Maps timm ViT weights to our sparse ViT architecture.

        Args:
            timm_model_name: Name of timm model to load weights from
        """
        if not HAS_TIMM:
            raise ImportError("timm is required to load pretrained weights")

        logger.info(f"Loading pretrained weights from {timm_model_name}...")

        # Load timm model
        timm_model = timm.create_model(timm_model_name, pretrained=True)

        # Map weights
        loaded_keys = []
        skipped_keys = []

        with torch.no_grad():
            # Patch embedding
            if hasattr(timm_model, 'patch_embed'):
                self.patch_embed.proj.weight.copy_(timm_model.patch_embed.proj.weight)
                self.patch_embed.proj.bias.copy_(timm_model.patch_embed.proj.bias)
                loaded_keys.append('patch_embed')

            # CLS token
            if hasattr(timm_model, 'cls_token'):
                self.cls_token.copy_(timm_model.cls_token)
                loaded_keys.append('cls_token')

            # Position embedding
            if hasattr(timm_model, 'pos_embed'):
                # Handle different sizes
                if self.pos_embed.shape == timm_model.pos_embed.shape:
                    self.pos_embed.copy_(timm_model.pos_embed)
                    loaded_keys.append('pos_embed')
                else:
                    logger.warning(f"pos_embed shape mismatch: {self.pos_embed.shape} vs {timm_model.pos_embed.shape}")
                    skipped_keys.append('pos_embed')

            # Transformer blocks
            for i, (sparse_block, timm_block) in enumerate(zip(self.blocks, timm_model.blocks)):
                # Attention QKV
                if hasattr(timm_block.attn, 'qkv'):
                    self.blocks[i].attn.qkv.weight.copy_(timm_block.attn.qkv.weight)
                    if timm_block.attn.qkv.bias is not None:
                        self.blocks[i].attn.qkv.bias.copy_(timm_block.attn.qkv.bias)

                # Attention projection
                if hasattr(timm_block.attn, 'proj'):
                    self.blocks[i].attn.proj.weight.copy_(timm_block.attn.proj.weight)
                    if timm_block.attn.proj.bias is not None:
                        self.blocks[i].attn.proj.bias.copy_(timm_block.attn.proj.bias)

                # MLP fc1
                if hasattr(timm_block.mlp, 'fc1'):
                    self.blocks[i].mlp.fc1.weight.copy_(timm_block.mlp.fc1.weight)
                    if timm_block.mlp.fc1.bias is not None:
                        self.blocks[i].mlp.fc1.bias.copy_(timm_block.mlp.fc1.bias)

                # MLP fc2
                if hasattr(timm_block.mlp, 'fc2'):
                    self.blocks[i].mlp.fc2.weight.copy_(timm_block.mlp.fc2.weight)
                    if timm_block.mlp.fc2.bias is not None:
                        self.blocks[i].mlp.fc2.bias.copy_(timm_block.mlp.fc2.bias)

                # Norm layers - copy weight to RMSNorm (skip bias since RMSNorm has no bias)
                if hasattr(timm_block, 'norm1'):
                    self.blocks[i].norm1.weight.copy_(timm_block.norm1.weight)
                if hasattr(timm_block, 'norm2'):
                    self.blocks[i].norm2.weight.copy_(timm_block.norm2.weight)

                loaded_keys.append(f'block_{i}')

            # Final norm
            if hasattr(timm_model, 'norm'):
                self.norm.weight.copy_(timm_model.norm.weight)
                loaded_keys.append('norm')

            # Head - only if num_classes matches
            if hasattr(timm_model, 'head') and hasattr(timm_model.head, 'weight'):
                if timm_model.head.weight.shape[0] == self.num_classes:
                    self.head.weight.copy_(timm_model.head.weight)
                    if timm_model.head.bias is not None:
                        self.head.bias.copy_(timm_model.head.bias)
                    loaded_keys.append('head')
                else:
                    logger.info(f"Head not loaded (num_classes: {timm_model.head.weight.shape[0]} -> {self.num_classes})")
                    skipped_keys.append('head')

        logger.info(f"Loaded pretrained weights: {len(loaded_keys)} components")
        if skipped_keys:
            logger.warning(f"Skipped: {skipped_keys}")

        # Clean up
        del timm_model

        return self


def create_sparse_vit(
    model_name: str = "sparse_vit_small",
    pretrained: bool = False,
    **kwargs
) -> SparseViT:
    """
    Factory function to create Sparse ViT models.

    Args:
        model_name: Model variant name
        pretrained: Whether to load pretrained weights from timm
        **kwargs: Additional arguments passed to SparseViT

    Returns:
        SparseViT model instance
    """
    configs = {
        "sparse_vit_tiny": {
            "embed_dim": 192,
            "depth": 12,
            "num_heads": 3,
            "head_dim": 64,  # Match timm's head_dim for pretrained
            "timm_model": "vit_tiny_patch16_224",
        },
        "sparse_vit_small": {
            "embed_dim": 384,
            "depth": 12,
            "num_heads": 6,
            "head_dim": 64,  # Match timm's head_dim for pretrained
            "timm_model": "vit_small_patch16_224",
        },
        "sparse_vit_base": {
            "embed_dim": 768,
            "depth": 12,
            "num_heads": 12,
            "head_dim": 64,  # Match timm's head_dim for pretrained
            "timm_model": "vit_base_patch16_224",
        },
    }

    if model_name not in configs:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(configs.keys())}")

    config = configs[model_name].copy()
    timm_model_name = config.pop("timm_model")
    config.update(kwargs)

    model = SparseViT(**config)

    if pretrained:
        model.load_pretrained_weights(timm_model_name)

    return model

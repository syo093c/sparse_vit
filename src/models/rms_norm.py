"""
RMSNorm implementation.

From the paper: "To ensure that zero values have a privileged meaning in the
residual stream, we use RMSNorm instead of LayerNorm."

RMSNorm normalizes by the root mean square, without subtracting the mean.
This preserves zero values, which is crucial for sparse activation patterns.
"""

import torch
import torch.nn as nn
from typing import Optional


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Unlike LayerNorm, RMSNorm does not subtract the mean, which preserves
    zero values in the activation. This is important for sparse models
    where zero has a special meaning.

    Reference: Zhang & Sennrich, 2019 - "Root Mean Square Layer Normalization"

    Args:
        dim: The dimension to normalize over
        eps: Small constant for numerical stability
        elementwise_affine: Whether to include learnable affine parameters
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization."""
        # Compute RMS: sqrt(mean(x^2))
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Normalized tensor of the same shape
        """
        output = self._norm(x.float()).type_as(x)

        if self.weight is not None:
            output = output * self.weight

        return output

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


def replace_layernorm_with_rmsnorm(module: nn.Module) -> nn.Module:
    """
    Recursively replace all LayerNorm modules with RMSNorm.

    Args:
        module: The module to modify

    Returns:
        The modified module with RMSNorm replacing LayerNorm
    """
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm):
            # Create RMSNorm with same dimension
            dim = child.normalized_shape[0] if isinstance(child.normalized_shape, tuple) else child.normalized_shape
            rmsnorm = RMSNorm(
                dim=dim,
                eps=child.eps,
                elementwise_affine=child.elementwise_affine,
            )
            # Copy weights if they exist
            if child.weight is not None and rmsnorm.weight is not None:
                rmsnorm.weight.data.copy_(child.weight.data)
            setattr(module, name, rmsnorm)
        else:
            replace_layernorm_with_rmsnorm(child)

    return module

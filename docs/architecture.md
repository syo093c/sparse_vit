# Technical Architecture

## Overview

This project implements a weight-sparse Vision Transformer based on the paper "Weight-sparse transformers have interpretable circuits".

## Core Components

### 1. Weight Sparsification

**File**: `src/models/sparse_layers.py`

#### Top-K Weight Selection

```python
def apply_weight_topk(weight, l0_frac, min_per_row=0, min_per_col=0):
    """
    Keep the top-k weights with largest absolute values, set the rest to zero.

    Args:
        weight: Weight tensor
        l0_frac: Fraction of weights to keep (0.01 = 1%)
        min_per_row: Minimum number of weights to keep per row
        min_per_col: Minimum number of weights to keep per column
    """
    k = max(1, int(weight.numel() * l0_frac))
    threshold = torch.topk(weight.abs().flatten(), k).values[-1]
    mask = weight.abs() >= threshold
    return weight * mask.float()
```

#### SparseLinear Layer

```python
class SparseLinear(nn.Module):
    """Linear layer with weight sparsity support"""

    def forward(self, x):
        # Apply Top-K sparsification
        sparse_weight = apply_weight_topk(self.weight, self.l0_frac)
        return F.linear(x, sparse_weight, self.bias)
```

### 2. Activation Sparsification

**File**: `src/models/sparse_layers.py`

#### AbsTopK Activation Function

```python
class AbsTopK(nn.Module):
    """
    Keep the k activations with largest absolute values, set the rest to zero.

    Unlike ReLU, AbsTopK can preserve negative activations.
    """

    def forward(self, x):
        k = max(1, int(x.shape[self.dim] * self.keep_frac))
        _, topk_indices = torch.topk(x.abs(), k, dim=self.dim)
        mask = torch.zeros_like(x).scatter_(self.dim, topk_indices, 1.0)
        return x * mask
```

**Application locations**:
- After RMSNorm output
- After Q/K/V projections
- After MLP intermediate layer

### 3. RMSNorm

**File**: `src/models/rms_norm.py`

```python
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    Unlike LayerNorm, RMSNorm does not subtract the mean,
    which keeps zero values as zero after normalization, preserving sparsity.
    """

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight
```

**Why use RMSNorm**:
- LayerNorm subtracts the mean, destroying the special meaning of zero values
- RMSNorm maintains `f(0) = 0`, zero input produces zero output
- This is crucial for interpretability of sparse representations

### 4. L0 Annealing Scheduler

**File**: `src/training/scheduler.py`

```python
class L0AnnealScheduler:
    """
    L0 Annealing Scheduler

    First 50% of training: Linear decrease from 1.0 (dense) to target_l0
    Last 50% of training: Maintain target_l0
    """

    def get_l0_frac(self, step):
        if step < self.warmup_steps:
            return 1.0  # Stay dense during warmup

        if step >= self.anneal_end_step:
            return self.target_l0  # Annealing complete

        # Linear annealing
        progress = (step - self.warmup_steps) / (self.anneal_end_step - self.warmup_steps)
        return 1.0 - (1.0 - self.target_l0) * progress
```

### 5. Sharkfin Learning Rate Schedule

**File**: `src/training/scheduler.py`

```python
class SharkfinLRScheduler:
    """
    Sharkfin Learning Rate Scheduler

    Features:
    1. Warmup phase: Linear increase to base_lr
    2. Decay phase: Cosine annealing to min_lr
    3. L0 scaling: lr *= sqrt(1/l0_frac), increase learning rate when sparse
    """
```

**Intuition behind L0 scaling**:
- When the model is sparser, each non-zero weight needs to carry more information
- Increasing learning rate allows these weights to learn faster

## Model Architecture

### SparseViT

**File**: `src/models/sparse_vit.py`

```
Input Image (3, 224, 224)
        │
        ▼
┌───────────────────┐
│  SparsePatchEmbed │  Split image into 14x14 patches
│  (SparseConv2d)   │  Each patch is 16x16 pixels
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  + CLS Token      │  Learnable classification token
│  + Position Embed │  Position encoding
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  SparseTransformer│  12 Transformer Blocks
│  Block × 12       │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  RMSNorm          │  Final normalization
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  SparseLinear     │  Classification head
│  (384 → 10)       │
└───────────────────┘
        │
        ▼
    Logits (10,)
```

### SparseTransformerBlock

```
Input (B, N, D)
        │
        ├──────────────────┐
        │                  │
        ▼                  │
┌───────────────────┐      │
│    RMSNorm        │      │
└───────────────────┘      │
        │                  │
        ▼                  │
┌───────────────────┐      │
│  SparseAttention  │      │
│  - SparseLinear   │      │
│  - AbsTopK        │      │
│  - Attention Sink │      │
└───────────────────┘      │
        │                  │
        ▼                  │
      (+)◄─────────────────┘  Residual
        │
        ├──────────────────┐
        │                  │
        ▼                  │
┌───────────────────┐      │
│    RMSNorm        │      │
└───────────────────┘      │
        │                  │
        ▼                  │
┌───────────────────┐      │
│    SparseMLP      │      │
│  - SparseLinear   │      │
│  - AbsTopK        │      │
└───────────────────┘      │
        │                  │
        ▼                  │
      (+)◄─────────────────┘  Residual
        │
        ▼
    Output (B, N, D)
```

## Hyperparameter Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| embed_dim | 384 | Embedding dimension |
| depth | 12 | Number of Transformer layers |
| num_heads | 6 | Number of attention heads |
| head_dim | 64 | Dimension per head |
| mlp_ratio | 4.0 | MLP expansion ratio |
| patch_size | 16 | Patch size |
| image_size | 224 | Input image size |
| target_l0 | 0.01 | Target weight sparsity (1%) |
| activation_l0 | 0.25 | Activation sparsity (25%) |

## Differences from Original Paper

| Aspect | Original Paper | This Implementation |
|--------|---------------|---------------------|
| Task | Python code completion | CIFAR-10 image classification |
| Model | GPT-2 style decoder | ViT encoder |
| Data scale | Billions of tokens | ~50k images |
| Head dim | 16 (very small) | 64 (standard) |
| Circuit pruning | Yes | Not implemented |

Core sparsity mechanisms remain consistent: Weight Top-K, Activation AbsTopK, L0 Annealing, RMSNorm.

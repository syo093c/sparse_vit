# Sparse ViT Documentation

CIFAR-10 image classification implementation based on the paper "Weight-sparse transformers have interpretable circuits" (OpenAI, 2025).

## Table of Contents

- [Installation Guide](installation.md)
- [Usage Guide](usage.md)
- [Technical Architecture](architecture.md)
- [Training Notes](training_notes.md)
- [API Reference](api_reference.md)

## Project Overview

This project implements a weight-sparse Vision Transformer (ViT). The core ideas come from OpenAI's paper, aiming to obtain interpretable neural network circuits through extreme sparsification (keeping only 1% non-zero weights).

### Core Features

1. **Weight Sparsity**: Top-K keeps only the K largest values in each weight matrix
2. **Activation Sparsity**: AbsTopK keeps activations with the largest absolute values
3. **L0 Annealing**: Gradually transition from dense to sparse during training
4. **RMSNorm**: Replaces LayerNorm to maintain the special meaning of zero values

### Quick Start

```bash
# Install dependencies
uv sync

# Run training
uv run python scripts/train.py --epochs 100 --target_l0 0.01

# View TensorBoard
tensorboard --logdir ./logs
```

## References

- [Weight-sparse transformers have interpretable circuits](https://arxiv.org/abs/2511.13653) - Leo Gao et al., OpenAI, 2025

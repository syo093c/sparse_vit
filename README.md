# Weight-Sparse ViT for CIFAR-10

Implementation based on the paper **"Weight-sparse transformers have interpretable circuits"** (OpenAI, 2025).

Using Vision Transformer (ViT) with weight-sparse training on the CIFAR-10 dataset to obtain interpretable neural network circuits.

## Core Ideas

1. **Weight Sparsity**: Use Top-K to keep only the K largest values in each weight matrix, setting the rest to zero
2. **Activation Sparsity**: Use AbsTopK activation function, keeping only the K activations with the largest absolute values
3. **L0 Annealing**: Gradually transition from dense to sparse during training
4. **RMSNorm**: Replace LayerNorm to give zero values special meaning

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for package management.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the project and install dependencies
cd sparse_net
uv sync
```

## Training

### Basic Training
```bash
uv run python scripts/train.py
```

### Custom Parameters
```bash
uv run python scripts/train.py \
    --model sparse_vit_small \
    --target_l0 0.01 \
    --epochs 100 \
    --batch_size 128 \
    --lr 0.001
```

### Quick Test
```bash
uv run python scripts/train.py --fast_dev_run
```

### Container Environment (Avoid Shared Memory Issues)
```bash
uv run python scripts/train.py --num_workers 0
```

## View TensorBoard

```bash
uv run tensorboard --logdir logs
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--target_l0` | 0.01 | Target weight retention ratio (1% = extremely sparse) |
| `--activation_l0` | 0.25 | Activation retention ratio (25%) |
| `--l0_anneal_frac` | 0.5 | L0 annealing training fraction (first 50%) |
| `--model` | sparse_vit_small | Model architecture |
| `--epochs` | 100 | Number of training epochs |
| `--num_workers` | 4 | Data loading threads (use 0 in containers) |

## Model Architecture

### Sparse ViT Small (Default)
- Embedding dim: 384
- Depth: 12 blocks
- Attention heads: 6
- Head dim: 64
- Parameters: ~16M (after sparsification ~160K non-zero)

## Project Structure

```
sparse_net/
├── pyproject.toml          # Project configuration and dependencies (uv)
├── uv.lock                 # Locked dependency versions
├── src/
│   ├── models/
│   │   ├── rms_norm.py      # RMSNorm
│   │   ├── sparse_layers.py # Sparse layers (TopK, AbsTopK, SparseLinear)
│   │   └── sparse_vit.py    # Sparse ViT model
│   ├── training/
│   │   ├── lightning_module.py # PyTorch Lightning module
│   │   ├── scheduler.py     # L0 annealing scheduler
│   │   └── callbacks.py     # Visualization callbacks
│   ├── data/
│   │   └── cifar10.py       # CIFAR-10 data module
│   └── utils/
│       ├── logging.py       # Loguru logging
│       └── visualization.py # Visualization tools
├── scripts/
│   └── train.py             # Training script
├── docs/                    # Documentation
│   ├── index.md
│   ├── installation.md
│   ├── usage.md
│   ├── architecture.md
│   ├── training_notes.md
│   └── api_reference.md
└── README.md
```

## Documentation

For detailed documentation, see [docs/](docs/index.md):

- [Installation Guide](docs/installation.md)
- [Usage Guide](docs/usage.md)
- [Technical Architecture](docs/architecture.md)
- [Training Notes](docs/training_notes.md)
- [API Reference](docs/api_reference.md)

## TensorBoard Visualization

During training, the following are recorded:
- Loss and accuracy curves
- L0 annealing progress
- Weight sparsity distribution
- Per-layer sparsity heatmap
- Sample prediction results

## Development

```bash
# Install development dependencies
uv sync --all-extras

# Run tests
uv run pytest

# Code formatting
uv run black src scripts
uv run ruff check src scripts

# Type checking
uv run mypy src
```

## References

```bibtex
@article{gao2025weightsparse,
  title={Weight-sparse transformers have interpretable circuits},
  author={Gao, Leo and Rajaram, Achyuta and Coxon, Jacob and Govande, Soham V. and Baker, Bowen and Mossing, Dan},
  journal={arXiv preprint arXiv:2511.13653},
  year={2025}
}
```

## License

MIT

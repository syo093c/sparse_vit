# Usage Guide

## Training the Model

### Basic Usage

```bash
uv run python scripts/train.py
```

### Command Line Arguments

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 100 | Number of training epochs |
| `--batch_size` | 128 | Batch size |
| `--lr` | 0.001 | Learning rate |
| `--target_l0` | 0.01 | Target L0 ratio (1% non-zero weights) |
| `--activation_l0` | 0.25 | Activation L0 ratio (25% non-zero activations) |
| `--l0_anneal_frac` | 0.5 | L0 annealing ratio (first 50% of training) |
| `--num_workers` | 4 | Data loading threads |
| `--seed` | 42 | Random seed |
| `--fast_dev_run` | False | Quick test mode |
| `--resume` | None | Resume training from checkpoint |

### Examples

```bash
# Standard training (1% sparsity)
uv run python scripts/train.py --epochs 100 --target_l0 0.01

# Higher sparsity (0.1% non-zero weights)
uv run python scripts/train.py --epochs 100 --target_l0 0.001

# Lower sparsity (10% non-zero weights)
uv run python scripts/train.py --epochs 100 --target_l0 0.1

# Container environment (disable multi-threading)
uv run python scripts/train.py --epochs 100 --num_workers 0

# Small batch size (memory constrained)
uv run python scripts/train.py --epochs 100 --batch_size 64

# Quick test
uv run python scripts/train.py --fast_dev_run

# Resume from checkpoint
uv run python scripts/train.py --resume checkpoints/last.ckpt
```

## Viewing Training Logs

### TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir ./logs

# Open http://localhost:6006 in browser
```

Available in TensorBoard:
- Training/validation loss curves
- Accuracy curves
- L0 annealing progress
- Sparsity changes
- Weight distribution histograms
- Gradient norms

### Log Files

Training logs are saved in the `logs/` directory:

```bash
# View latest log
tail -f logs/sparse_vit_*.log
```

## Model Checkpoints

Checkpoints are saved in the `checkpoints/` directory:

- `best.ckpt`: Best performing model on validation set
- `last.ckpt`: Model from the last epoch

## Output Directory Structure

```
sparse_net/
├── logs/
│   ├── sparse_vit_l0{target}_*/     # TensorBoard logs
│   │   └── version_0/
│   │       ├── events.out.tfevents.*
│   │       └── hparams.yaml
│   └── sparse_vit_*.log             # Text logs
├── checkpoints/
│   ├── best.ckpt
│   └── last.ckpt
└── data/
    └── cifar-10-batches-py/         # CIFAR-10 dataset
```

## Evaluating the Model

Test set evaluation runs automatically after training. You can also evaluate manually:

```python
import torch
from src.models.sparse_vit import SparseViT
from src.training.lightning_module import SparseViTLightningModule

# Load model
checkpoint = torch.load("checkpoints/best.ckpt")
model = SparseViT(...)
lightning_module = SparseViTLightningModule.load_from_checkpoint(
    "checkpoints/best.ckpt",
    model=model
)

# Get sparsity statistics
stats = model.get_sparsity_stats()
print(f"Sparsity: {stats['actual_sparsity']:.2%}")
print(f"Non-zero params: {stats['total_nonzero']:,}/{stats['total_params']:,}")
```

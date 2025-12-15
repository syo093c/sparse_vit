# Installation Guide

## System Requirements

- Python 3.10+
- CUDA 11.8+ (optional, for GPU training)
- 8GB+ RAM
- 2GB+ disk space

## Installation with uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package manager.

### Install uv

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or using pip
pip install uv
```

### Install Project Dependencies

```bash
# Clone the project
git clone <repository-url>
cd sparse_net

# Sync dependencies with uv (automatically creates virtual environment)
uv sync

# Verify installation
uv run python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

### Install Development Dependencies

```bash
# Install complete dependencies including dev tools
uv sync --all-extras
```

## Common uv Commands

```bash
# Run Python scripts
uv run python scripts/train.py

# Add new dependency
uv add package_name

# Add development dependency
uv add --dev package_name

# Update all dependencies
uv sync --upgrade

# List installed packages
uv pip list

# Export requirements.txt (for compatibility)
uv pip compile pyproject.toml -o requirements.txt
```

## Project Structure

```
sparse_net/
├── pyproject.toml      # Project configuration and dependency definitions
├── uv.lock             # Locked dependency versions
├── .venv/              # Virtual environment (auto-created by uv)
├── src/                # Source code
├── scripts/            # Training scripts
├── docs/               # Documentation
├── tests/              # Tests
└── data/               # Data directory
```

## Dependencies

### Core Dependencies

| Package | Version | Description |
|---------|---------|-------------|
| torch | >=2.0.0 | PyTorch deep learning framework |
| torchvision | >=0.15.0 | Computer vision utilities |
| pytorch-lightning | >=2.0.0 | Training framework |
| torchmetrics | >=1.0.0 | Evaluation metrics |
| timm | >=0.9.0 | Pretrained model library |
| loguru | >=0.7.0 | Logging library |
| tensorboard | >=2.14.0 | Visualization |
| einops | >=0.7.0 | Tensor operations |

### Development Dependencies

| Package | Description |
|---------|-------------|
| pytest | Testing framework |
| black | Code formatter |
| ruff | Linter |
| mypy | Type checker |

## Troubleshooting

### 1. Insufficient Shared Memory (Bus Error)

You may encounter this issue in container environments:

```
ERROR: Unexpected bus error encountered in worker.
This might be caused by insufficient shared memory (shm).
```

**Solution**: Use `--num_workers 0` to disable multi-process data loading:

```bash
uv run python scripts/train.py --num_workers 0
```

### 2. CUDA Out of Memory

**Solution**: Reduce batch size:

```bash
uv run python scripts/train.py --batch_size 64
```

### 3. CPU Training Too Slow

CPU training is very slow (each epoch may take 30+ minutes). Recommendations:

- Use GPU training
- Reduce number of epochs for testing
- Use `--fast_dev_run` for quick validation

```bash
# Quick test
uv run python scripts/train.py --fast_dev_run
```

### 4. uv Cannot Find Python

```bash
# Install specific Python version
uv python install 3.11

# Or specify Python version
uv sync --python 3.11
```

### 5. Dependency Conflicts

```bash
# Clear cache and reinstall
rm -rf .venv uv.lock
uv sync
```

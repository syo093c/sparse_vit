# Training Notes

## Training Configuration

### Recommended Configuration

```bash
# GPU training (recommended, high performance)
uv run python scripts/train.py \
    --epochs 100 \
    --batch_size 128 \
    --target_l0 0.01 \
    --lr 0.001 \
    --num_workers 4 \
    --compile  # Use torch.compile for acceleration (requires Python < 3.14)

# GPU training (large batch, faster)
uv run python scripts/train.py \
    --epochs 100 \
    --batch_size 256 \
    --target_l0 0.01 \
    --num_workers 8

# CPU training (slow, for testing only)
uv run python scripts/train.py \
    --epochs 10 \
    --batch_size 64 \
    --target_l0 0.01 \
    --num_workers 0
```

## GPU Optimization

### Automatically Enabled Optimizations

The training script automatically detects GPU and enables the following optimizations:

1. **TF32 (TensorFloat-32)**
   - Automatically enabled on Ampere+ GPUs (RTX 30xx, A100)
   - Provides near-FP32 precision with 3-8x speed improvement

2. **cuDNN Benchmark**
   - Automatically selects the fastest convolution algorithm
   - First run will be slightly slower, then accelerates

3. **Mixed Precision (AMP)**
   - Uses `--precision 16-mixed` by default
   - Reduces memory usage by ~50%, 2-3x speed improvement

### Manual Optimization Options

```bash
# Use torch.compile (Python < 3.14)
uv run python scripts/train.py --compile --compile_mode max-autotune

# Larger batch size (if memory allows)
uv run python scripts/train.py --batch_size 256

# More data workers
uv run python scripts/train.py --num_workers 8
```

### Performance Tips

| Setting | Recommended | Description |
|---------|-------------|-------------|
| `batch_size` | 128-256 | As large as GPU memory allows |
| `num_workers` | 4-8 | Usually set to CPU core count |
| `precision` | 16-mixed | Recommended for most cases |
| `--compile` | Enable | Use when Python < 3.14 |

### Optimizer Configuration (from paper)

```python
optimizer = AdamW(
    lr=0.001,
    betas=(0.9, 0.95),
    weight_decay=0.1,
    eps=0.1  # Larger epsilon for stability
)
```

## Training Phases

### Phase 1: Warmup (First 5 epochs)

- L0 = 1.0 (fully dense)
- Learning rate linearly increases from 0 to base_lr
- Model learns basic features

### Phase 2: L0 Annealing (Epochs 5-50)

- L0 linearly decreases from 1.0 to 0.01
- Model gradually adapts to sparsity constraints
- Learning rate scales with L0: `lr *= sqrt(1/l0)`

### Phase 3: Sparse Training (Epochs 50-100)

- L0 = 0.01 (1% non-zero weights)
- Model fine-tunes under extreme sparsity
- Learning rate continues cosine annealing

## Monitoring Metrics

### TensorBoard Metrics

| Metric | Description | Healthy Range |
|--------|-------------|---------------|
| `train/loss` | Training loss | Should steadily decrease |
| `train/acc` | Training accuracy | Should steadily increase |
| `val/loss` | Validation loss | Should be close to training loss |
| `val/acc` | Validation accuracy | Target >80% |
| `train/l0_frac` | Current L0 fraction | Should anneal as planned |
| `sparsity/actual_sparsity` | Actual sparsity | Should approach 1 - L0 |
| `train/grad_norm` | Gradient norm | Should be <1.0 (after clipping) |

### Example Log Output

```
Epoch 0  | L0: 1.0000 | Sparsity: 0.00%  | NonZero: 16,224,000/16,224,000
Epoch 25 | L0: 0.5050 | Sparsity: 49.50% | NonZero: 8,193,120/16,224,000
Epoch 50 | L0: 0.0100 | Sparsity: 98.80% | NonZero: 194,688/16,224,000
Epoch 99 | L0: 0.0100 | Sparsity: 98.80% | NonZero: 194,688/16,224,000
```

## Common Issues

### 1. Training Instability / Loss Explosion

**Symptoms**: Loss suddenly becomes NaN or very large

**Causes**:
- Learning rate too high
- L0 annealing too fast
- Gradient explosion

**Solutions**:
```bash
# Lower learning rate
uv run python scripts/train.py --lr 0.0005

# Increase warmup
uv run python scripts/train.py --warmup_epochs 10
```

### 2. Accuracy Too Low

**Symptoms**: Validation accuracy <70%

**Causes**:
- L0 target too aggressive
- Insufficient training time
- Model capacity too small

**Solutions**:
```bash
# Use higher L0 (more non-zero weights)
uv run python scripts/train.py --target_l0 0.05

# Train longer
uv run python scripts/train.py --epochs 200
```

### 3. Overfitting

**Symptoms**: High training accuracy, low validation accuracy

**Causes**:
- Sparsification itself has regularization effect, overfitting is uncommon
- May be due to insufficient data augmentation

**Solutions**:
- Increase dropout (modify model code)
- Increase weight_decay
- Reduce training epochs

### 4. CPU Training Too Slow

**Estimated time**:
- GPU (RTX 3090): ~2 hours / 100 epochs
- CPU (4 cores): ~10+ hours / 100 epochs

**Recommendations**:
- Use GPU
- Reduce epochs for experiments
- Use smaller model configuration

## Experimental Records

### Baseline Results

| Configuration | Sparsity | Test Accuracy | Notes |
|--------------|----------|---------------|-------|
| Dense ViT | 0% | ~90% | No sparsification |
| L0=0.1 | 90% | ~85% | 10% non-zero weights |
| L0=0.01 | 99% | ~75-80% | 1% non-zero weights |
| L0=0.001 | 99.9% | ~60% | 0.1% non-zero weights |

### Key Findings

1. **Sparsity-Accuracy Trade-off**: Higher sparsity reduces accuracy but improves interpretability

2. **L0 Annealing is Important**: Training directly from sparse performs poorly, need to gradually anneal from dense

3. **Activation Sparsity Complements Weight Sparsity**: Using both weight and activation sparsity works better

4. **RMSNorm is Necessary**: Using LayerNorm destroys interpretability of sparse representations

## Next Steps

- [ ] Implement Circuit Pruning
- [ ] Visualize learned sparse circuits
- [ ] Try smaller head_dim (e.g., 16)
- [ ] Test on larger datasets (ImageNet)

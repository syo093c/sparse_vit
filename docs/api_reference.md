# API Reference

## Models

### SparseViT

```python
from src.models.sparse_vit import SparseViT

model = SparseViT(
    image_size=224,        # Input image size
    patch_size=16,         # Patch size
    in_channels=3,         # Number of input channels
    num_classes=10,        # Number of classification classes
    embed_dim=384,         # Embedding dimension
    depth=12,              # Number of Transformer layers
    num_heads=6,           # Number of attention heads
    mlp_ratio=4.0,         # MLP expansion ratio
    drop_rate=0.0,         # Dropout rate
    attn_drop_rate=0.0,    # Attention dropout rate
    l0_frac=1.0,           # Initial L0 fraction
    activation_l0=0.25,    # Activation L0 fraction
    use_attention_sink=True,  # Whether to use Attention Sink
)
```

#### Methods

```python
# Forward pass
logits = model(x)  # x: (B, 3, 224, 224) -> logits: (B, 10)

# Update L0 fraction
model.update_l0(l0_frac=0.01)

# Get sparsity statistics
stats = model.get_sparsity_stats()
# stats = {
#     'current_l0_frac': 0.01,
#     'actual_sparsity': 0.988,
#     'total_params': 16224000,
#     'total_nonzero': 194688,
#     'blocks': [...]
# }
```

### SparseLinear

```python
from src.models.sparse_layers import SparseLinear

layer = SparseLinear(
    in_features=384,
    out_features=384,
    bias=True,
    l0_frac=0.01,          # Weight sparsity fraction
    min_per_row=0,         # Minimum non-zero weights per row
    min_per_col=0,         # Minimum non-zero weights per column
)

# Update L0
layer.l0_frac = 0.05

# Get sparsity
stats = layer.get_sparsity_stats()
```

### AbsTopK

```python
from src.models.sparse_layers import AbsTopK

activation = AbsTopK(
    keep_frac=0.25,  # Keep 25% of activations
    dim=-1,          # Dimension to sparsify along
)

# Forward pass
sparse_x = activation(x)  # 75% of activations are set to zero
```

### RMSNorm

```python
from src.models.rms_norm import RMSNorm

norm = RMSNorm(
    dim=384,         # Normalization dimension
    eps=1e-6,        # Numerical stability
)

# Forward pass
normalized_x = norm(x)
```

## Training

### SparseViTLightningModule

```python
from src.training.lightning_module import SparseViTLightningModule

lightning_module = SparseViTLightningModule(
    model=model,
    learning_rate=1e-3,
    weight_decay=0.1,
    betas=(0.9, 0.95),
    eps=0.1,
    warmup_epochs=5,
    max_epochs=100,
    target_l0=0.01,
    l0_anneal_frac=0.5,
    log_sparsity_every_n_steps=100,
    gradient_clip_val=1.0,
)
```

### L0AnnealScheduler

```python
from src.training.scheduler import L0AnnealScheduler

scheduler = L0AnnealScheduler(
    target_l0=0.01,        # Target L0 fraction
    total_steps=39000,     # Total training steps
    anneal_frac=0.5,       # Fraction of training for annealing
    warmup_steps=1950,     # Warmup steps
)

# Get current L0
l0_frac = scheduler.get_l0_frac(step=10000)
```

### SharkfinLRScheduler

```python
from src.training.scheduler import SharkfinLRScheduler

lr_scheduler = SharkfinLRScheduler(
    base_lr=1e-3,
    total_steps=39000,
    warmup_steps=1950,
    min_lr=1e-6,
    l0_scheduler=l0_scheduler,  # Optional, for L0 scaling
)

# Get current learning rate
lr = lr_scheduler.get_lr(step=10000)
```

## Data

### CIFAR10DataModule

```python
from src.data.cifar10 import CIFAR10DataModule

datamodule = CIFAR10DataModule(
    data_dir="./data",
    batch_size=128,
    num_workers=4,
    image_size=224,
    augmentation=True,
    pin_memory=True,
)

# Prepare data
datamodule.prepare_data()  # Download dataset
datamodule.setup("fit")    # Setup train/val splits

# Get DataLoaders
train_loader = datamodule.train_dataloader()
val_loader = datamodule.val_dataloader()
test_loader = datamodule.test_dataloader()

# Class information
print(datamodule.num_classes)   # 10
print(datamodule.class_names)   # ['airplane', 'automobile', ...]
```

## Utility Functions

### apply_weight_topk

```python
from src.models.sparse_layers import apply_weight_topk

# Apply Top-K sparsification to weights
sparse_weight = apply_weight_topk(
    weight=weight,         # Original weight tensor
    l0_frac=0.01,          # Retention fraction
    min_per_row=0,         # Minimum to keep per row
    min_per_col=0,         # Minimum to keep per column
)
```

### Logging Utilities

```python
from src.utils.logging import setup_logging, get_logger

# Setup logging
setup_logging(log_file="logs/train.log", level="INFO")

# Get logger
logger = get_logger("my_module")
logger.info("Training started")
logger.debug("Debug message")
```

## Callbacks

### SparsityVisualizationCallback

```python
from src.training.callbacks import SparsityVisualizationCallback

callback = SparsityVisualizationCallback(
    log_every_n_epochs=10,  # Log every 10 epochs
)
```

### L0ProgressCallback

```python
from src.training.callbacks import L0ProgressCallback

callback = L0ProgressCallback()
```

## Complete Training Example

```python
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from src.models.sparse_vit import SparseViT
from src.training.lightning_module import SparseViTLightningModule
from src.training.callbacks import SparsityVisualizationCallback
from src.data.cifar10 import CIFAR10DataModule

# Data
datamodule = CIFAR10DataModule(batch_size=128)

# Model
model = SparseViT(
    num_classes=10,
    embed_dim=384,
    depth=12,
    num_heads=6,
)

# Lightning module
lightning_module = SparseViTLightningModule(
    model=model,
    target_l0=0.01,
    max_epochs=100,
)

# Trainer
trainer = pl.Trainer(
    max_epochs=100,
    accelerator="auto",
    logger=TensorBoardLogger("logs", name="sparse_vit"),
    callbacks=[
        ModelCheckpoint(monitor="val/acc", mode="max"),
        SparsityVisualizationCallback(),
    ],
)

# Train
trainer.fit(lightning_module, datamodule)
trainer.test(lightning_module, datamodule)
```

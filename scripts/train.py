#!/usr/bin/env python3
"""
Training script for Sparse ViT on CIFAR-10.

Based on: "Weight-sparse transformers have interpretable circuits"

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/config.yaml
    python scripts/train.py --epochs 50 --target_l0 0.05
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
    RichProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.sparse_vit import SparseViT, create_sparse_vit
from src.training.lightning_module import SparseViTLightningModule
from src.training.callbacks import (
    SparsityLoggerCallback,
    SparsityVisualizationCallback,
    AttentionVisualizationCallback,
    L0ProgressCallback,
)
from src.data.cifar10 import CIFAR10DataModule
from src.utils.logging import setup_logging, get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Sparse ViT on CIFAR-10",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config file",
    )

    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="sparse_vit_small",
        choices=["sparse_vit_tiny", "sparse_vit_small", "sparse_vit_base"],
        help="Model architecture",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load pretrained weights from timm (ImageNet)",
    )
    parser.add_argument(
        "--embed_dim",
        type=int,
        default=None,
        help="Embedding dimension (overrides model default)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="Number of transformer blocks",
    )

    # Sparsity arguments
    parser.add_argument(
        "--target_l0",
        type=float,
        default=0.01,
        help="Target L0 fraction (fraction of weights to keep)",
    )
    parser.add_argument(
        "--activation_l0",
        type=float,
        default=0.25,
        help="Activation sparsity (fraction of activations to keep)",
    )
    parser.add_argument(
        "--l0_anneal_frac",
        type=float,
        default=0.5,
        help="Fraction of training to anneal L0",
    )

    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.1,
        help="Weight decay",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        help="Number of warmup epochs",
    )

    # Data arguments
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Data directory",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Input image size",
    )

    # Logging arguments
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs",
        help="Log directory",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name (auto-generated if None)",
    )

    # Hardware arguments
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="Accelerator (auto, cpu, gpu, mps)",
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of devices",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="16-mixed",
        help="Training precision",
    )

    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Run a quick test",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile for faster training (requires PyTorch 2.0+)",
    )
    parser.add_argument(
        "--compile_mode",
        type=str,
        default="reduce-overhead",
        choices=["default", "reduce-overhead", "max-autotune"],
        help="torch.compile mode",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def main():
    """Main training function."""
    args = parse_args()

    # Load config file
    config = load_config(args.config)

    # Generate experiment name
    if args.experiment_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_name = f"sparse_vit_l0{args.target_l0}_{timestamp}"

    # Setup logging
    setup_logging(
        log_dir=args.log_dir,
        experiment_name=args.experiment_name,
    )
    logger = get_logger("main")

    logger.info("=" * 60)
    logger.info("Sparse ViT Training on CIFAR-10")
    logger.info("Based on: Weight-sparse transformers have interpretable circuits")
    logger.info("=" * 60)

    # GPU optimizations
    if torch.cuda.is_available():
        # Enable TF32 for faster computation on Ampere+ GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Enable cudnn benchmark for consistent input sizes
        torch.backends.cudnn.benchmark = True
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        logger.info("Enabled TF32 and cuDNN benchmark for faster training")

    # Set seed
    pl.seed_everything(args.seed)

    # Log configuration
    logger.info(f"Configuration:")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Target L0: {args.target_l0} ({args.target_l0*100:.1f}% non-zero weights)")
    logger.info(f"  Activation L0: {args.activation_l0}")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Learning rate: {args.lr}")

    # Create data module
    logger.info("Creating data module...")
    datamodule = CIFAR10DataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        augmentation=True,
    )

    # Create model
    logger.info("Creating Sparse ViT model...")
    model_kwargs = {
        "img_size": args.image_size,
        "num_classes": 10,
        "target_l0_frac": args.target_l0,
        "activation_l0": args.activation_l0,
    }

    # Override with command line args if provided
    if args.embed_dim is not None:
        model_kwargs["embed_dim"] = args.embed_dim
    if args.depth is not None:
        model_kwargs["depth"] = args.depth

    model = create_sparse_vit(args.model, pretrained=args.pretrained, **model_kwargs)

    if args.pretrained:
        logger.info("Loaded pretrained ImageNet weights from timm")

    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model created with {total_params:,} total parameters")
    logger.info(f"Target non-zero parameters: ~{int(total_params * args.target_l0):,}")

    # Compile model for faster training
    if args.compile and hasattr(torch, "compile"):
        logger.info(f"Compiling model with mode='{args.compile_mode}'...")
        model = torch.compile(model, mode=args.compile_mode)
        logger.info("Model compiled successfully")

    # Create Lightning module
    logger.info("Creating Lightning module...")
    lightning_module = SparseViTLightningModule(
        model=model,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs,
        target_l0=args.target_l0,
        l0_anneal_frac=args.l0_anneal_frac,
    )

    # Setup callbacks
    callbacks = [
        # Checkpointing
        ModelCheckpoint(
            dirpath=os.path.join(args.log_dir, args.experiment_name, "checkpoints"),
            filename="sparse_vit-{epoch:02d}-{val_acc:.4f}",
            monitor="val/acc",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
        # Learning rate monitoring
        LearningRateMonitor(logging_interval="step"),
        # Sparsity logging
        SparsityLoggerCallback(log_every_n_steps=100),
        SparsityVisualizationCallback(log_every_n_epochs=5),
        L0ProgressCallback(log_every_n_steps=50),
        # Attention visualization
        AttentionVisualizationCallback(log_every_n_epochs=10),
        # Progress bar
        RichProgressBar(),
    ]

    # Setup logger
    tb_logger = TensorBoardLogger(
        save_dir=args.log_dir,
        name=args.experiment_name,
        default_hp_metric=True,
    )

    # Create trainer
    logger.info("Creating trainer...")
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        callbacks=callbacks,
        logger=tb_logger,
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        fast_dev_run=args.fast_dev_run,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # Train
    logger.info("Starting training...")
    logger.info(f"TensorBoard logs: {tb_logger.log_dir}")
    logger.info(f"Run 'tensorboard --logdir {args.log_dir}' to view logs")

    trainer.fit(
        lightning_module,
        datamodule=datamodule,
        ckpt_path=args.resume,
    )

    # Test
    logger.info("Running test evaluation...")
    trainer.test(lightning_module, datamodule=datamodule)

    # Final statistics
    logger.info("=" * 60)
    logger.info("Training completed!")
    stats = model.get_sparsity_stats()
    logger.info(f"Final sparsity: {stats['actual_sparsity']:.2%}")
    logger.info(f"Non-zero parameters: {stats['total_nonzero']:,}/{stats['total_params']:,}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

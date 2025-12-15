"""
CIFAR-10 DataModule for PyTorch Lightning.
"""

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import pytorch_lightning as pl
from typing import Optional, Tuple


class CIFAR10DataModule(pl.LightningDataModule):
    """
    CIFAR-10 DataModule for ViT training.

    Handles data loading, preprocessing, and augmentation for CIFAR-10.
    Resizes images to 224x224 for ViT compatibility.

    Args:
        data_dir: Directory to store/load data
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        image_size: Target image size (default 224 for ViT)
        augmentation: Whether to use data augmentation
    """

    # CIFAR-10 statistics
    MEAN = (0.4914, 0.4822, 0.4465)
    STD = (0.2470, 0.2435, 0.2616)
    NUM_CLASSES = 10
    CLASS_NAMES = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        num_workers: int = 4,
        image_size: int = 224,
        augmentation: bool = True,
        pin_memory: bool = True,
        persistent_workers: bool = True,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.augmentation = augmentation
        # Only pin memory if CUDA is available
        self.pin_memory = pin_memory and torch.cuda.is_available()
        # Persistent workers for faster data loading (only if num_workers > 0)
        self.persistent_workers = persistent_workers and num_workers > 0

        self.train_dataset: Optional[torchvision.datasets.CIFAR10] = None
        self.val_dataset: Optional[torchvision.datasets.CIFAR10] = None
        self.test_dataset: Optional[torchvision.datasets.CIFAR10] = None

    def prepare_data(self):
        """Download CIFAR-10 dataset."""
        torchvision.datasets.CIFAR10(self.data_dir, train=True, download=True)
        torchvision.datasets.CIFAR10(self.data_dir, train=False, download=True)

    def setup(self, stage: Optional[str] = None):
        """Setup datasets for each stage."""
        if stage == "fit" or stage is None:
            self.train_dataset = torchvision.datasets.CIFAR10(
                self.data_dir,
                train=True,
                transform=self._get_train_transform(),
            )
            self.val_dataset = torchvision.datasets.CIFAR10(
                self.data_dir,
                train=False,
                transform=self._get_val_transform(),
            )

        if stage == "test" or stage is None:
            self.test_dataset = torchvision.datasets.CIFAR10(
                self.data_dir,
                train=False,
                transform=self._get_val_transform(),
            )

    def _get_train_transform(self) -> transforms.Compose:
        """Get training transforms with augmentation."""
        transform_list = []

        # Resize to ViT input size
        transform_list.append(transforms.Resize(self.image_size))

        if self.augmentation:
            # Data augmentation
            transform_list.extend([
                transforms.RandomCrop(self.image_size, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                ),
            ])

        # To tensor and normalize
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(self.MEAN, self.STD),
        ])

        return transforms.Compose(transform_list)

    def _get_val_transform(self) -> transforms.Compose:
        """Get validation/test transforms without augmentation."""
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(self.MEAN, self.STD),
        ])

    def train_dataloader(self) -> DataLoader:
        """Get training dataloader with optimized settings."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
            persistent_workers=self.persistent_workers,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=2 if self.num_workers > 0 else None,
        )

    @property
    def num_classes(self) -> int:
        """Get number of classes."""
        return self.NUM_CLASSES

    @property
    def class_names(self) -> list:
        """Get class names."""
        return self.CLASS_NAMES

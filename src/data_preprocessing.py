"""
Data preprocessing pipeline for Chest X-Ray dataset.

Handles downloading, loading, transforming, and batching the
Kaggle Chest X-Ray Pneumonia dataset for DCGAN training.
"""

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


IMG_SIZE = 256
BATCH_SIZE = 16
NORMALIZATION_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def get_transforms(img_size=IMG_SIZE):
    """Get the image transformation pipeline."""
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(*NORMALIZATION_STATS),
    ])


def load_dataset(dataset_path, img_size=IMG_SIZE, batch_size=BATCH_SIZE):
    """Load and prepare the chest X-ray dataset.

    Args:
        dataset_path: Path to the training image directory.
        img_size: Target image resolution (default: 256).
        batch_size: Batch size for the DataLoader (default: 16).

    Returns:
        DataLoader for the training dataset.
    """
    dataset = ImageFolder(dataset_path, transform=get_transforms(img_size))
    loader = DataLoader(
        dataset, batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    return loader


def denormalize(tensor_images):
    """Reverse normalization for visualization."""
    return tensor_images * NORMALIZATION_STATS[1][0] + NORMALIZATION_STATS[0][0]


class DeviceDataLoader:
    """Wrapper that transfers batches to the target device automatically."""

    def __init__(self, data_loader, device):
        self.data_loader = data_loader
        self.device = device

    def __iter__(self):
        for batch in self.data_loader:
            yield [
                x.to(self.device, non_blocking=True) if isinstance(x, torch.Tensor) else x
                for x in batch
            ]

    def __len__(self):
        return len(self.data_loader)

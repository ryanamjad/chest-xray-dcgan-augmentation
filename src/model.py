"""
DCGAN Model Architecture for Chest X-Ray Image Generation.

Implements the Discriminator and Generator networks using PyTorch.
- Generator: Maps latent vectors (512-dim) to 256x256 RGB images
- Discriminator: Classifies 256x256 RGB images as real or fake
"""

import torch.nn as nn


LATENT_DIMENSION = 512
IMG_SIZE = 256


def build_discriminator():
    """Build the discriminator network.

    Architecture:
        Conv2d(3 -> 32) -> BN -> LeakyReLU
        Conv2d(32 -> 64) -> BN -> LeakyReLU
        Conv2d(64 -> 128) -> BN -> LeakyReLU
        Conv2d(128 -> 1) -> Flatten -> Sigmoid
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=6, stride=4, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(32, 64, kernel_size=6, stride=4, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(64, 128, kernel_size=6, stride=4, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(128, 1, kernel_size=4, stride=1, padding=0, bias=False),
        nn.Flatten(),
        nn.Sigmoid(),
    )


def build_generator(latent_dim=LATENT_DIMENSION):
    """Build the generator network.

    Architecture:
        ConvTranspose2d(512 -> 128) -> BN -> ReLU
        ConvTranspose2d(128 -> 64) -> BN -> ReLU
        ConvTranspose2d(64 -> 32) -> BN -> ReLU
        ConvTranspose2d(32 -> 3) -> Tanh
    """
    return nn.Sequential(
        nn.ConvTranspose2d(latent_dim, 128, kernel_size=4, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(128, 64, kernel_size=6, stride=4, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(64, 32, kernel_size=6, stride=4, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(32, 3, kernel_size=6, stride=4, padding=1, bias=False),
        nn.Tanh(),
    )

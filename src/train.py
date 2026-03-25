"""
Training script for the DCGAN on Chest X-Ray images.

Usage:
    python train.py --dataset_path /path/to/chest_xray/train --epochs 100

Trains the Generator and Discriminator using adversarial training with
Binary Cross-Entropy loss and Adam optimizer (lr=0.0001, betas=(0.5, 0.999)).
"""

import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from model import build_discriminator, build_generator, LATENT_DIMENSION
from data_preprocessing import load_dataset, DeviceDataLoader


def train_step_discriminator(discriminator, generator, real_images, criterion, optimizer, device):
    """Single training step for the discriminator."""
    batch_size = real_images.size(0)
    real_labels = torch.ones(batch_size, 1, device=device)
    fake_labels = torch.zeros(batch_size, 1, device=device)

    # Loss on real images
    real_preds = discriminator(real_images)
    loss_real = criterion(real_preds, real_labels)
    real_score = real_preds.mean().item()

    # Loss on fake images
    latent = torch.randn(batch_size, LATENT_DIMENSION, 1, 1, device=device)
    fake_images = generator(latent)
    fake_preds = discriminator(fake_images.detach())
    loss_fake = criterion(fake_preds, fake_labels)
    fake_score = fake_preds.mean().item()

    # Update discriminator
    loss = loss_real + loss_fake
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item(), real_score, fake_score


def train_step_generator(discriminator, generator, batch_size, criterion, optimizer, device):
    """Single training step for the generator."""
    latent = torch.randn(batch_size, LATENT_DIMENSION, 1, 1, device=device)
    fake_images = generator(latent)
    preds = discriminator(fake_images)
    targets = torch.ones(batch_size, 1, device=device)

    loss = criterion(preds, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def train(dataset_path, epochs=100, lr=0.0001, batch_size=16, output_dir="generated_outputs"):
    """Full training loop for the DCGAN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    loader = load_dataset(dataset_path, batch_size=batch_size)
    loader = DeviceDataLoader(loader, device)

    # Models
    discriminator = build_discriminator().to(device)
    generator = build_generator().to(device)

    # Optimizers and loss
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    # Fixed latent vectors for tracking progress
    fixed_latent = torch.randn(64, LATENT_DIMENSION, 1, 1, device=device)
    os.makedirs(output_dir, exist_ok=True)

    # Training
    history = {"g_loss": [], "d_loss": [], "real_score": [], "fake_score": []}

    for epoch in range(epochs):
        d_losses, g_losses, r_scores, f_scores = [], [], [], []

        for images, _ in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            d_loss, r_score, f_score = train_step_discriminator(
                discriminator, generator, images, criterion, opt_d, device
            )
            g_loss = train_step_generator(
                discriminator, generator, images.size(0), criterion, opt_g, device
            )
            d_losses.append(d_loss)
            g_losses.append(g_loss)
            r_scores.append(r_score)
            f_scores.append(f_score)

        # Epoch averages
        avg_d = sum(d_losses) / len(d_losses)
        avg_g = sum(g_losses) / len(g_losses)
        avg_r = sum(r_scores) / len(r_scores)
        avg_f = sum(f_scores) / len(f_scores)

        history["d_loss"].append(avg_d)
        history["g_loss"].append(avg_g)
        history["real_score"].append(avg_r)
        history["fake_score"].append(avg_f)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"loss_d={avg_d:.4f} loss_g={avg_g:.4f} "
            f"real_score={avg_r:.4f} fake_score={avg_f:.4f}"
        )

        # Save sample images
        with torch.no_grad():
            samples = generator(fixed_latent)
            from torchvision.utils import save_image
            save_image(
                samples * 0.5 + 0.5,
                os.path.join(output_dir, f"synthetic-images-{epoch+1:04d}.png"),
                nrow=8,
            )

    # Save models
    torch.save(generator.state_dict(), os.path.join(output_dir, "generator.pth"))
    torch.save(discriminator.state_dict(), os.path.join(output_dir, "discriminator.pth"))
    print(f"Models saved to {output_dir}/")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DCGAN on Chest X-Ray images")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to training images")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="generated_outputs")
    args = parser.parse_args()

    train(args.dataset_path, args.epochs, args.lr, args.batch_size, args.output_dir)

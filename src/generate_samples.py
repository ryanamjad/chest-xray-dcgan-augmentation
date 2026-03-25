"""
Generate synthetic chest X-ray images from a trained DCGAN generator.

Usage:
    python generate_samples.py --model_path generator.pth --num_images 64 --output_dir samples/
"""

import argparse
import os

import torch
from torchvision.utils import save_image

from model import build_generator, LATENT_DIMENSION


def generate(model_path, num_images=64, output_dir="samples", grid=True):
    """Generate synthetic chest X-ray images using a trained generator."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = build_generator().to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        latent = torch.randn(num_images, LATENT_DIMENSION, 1, 1, device=device)
        images = generator(latent)
        images = images * 0.5 + 0.5  # Denormalize to [0, 1]

        if grid:
            save_image(images, os.path.join(output_dir, "generated_grid.png"), nrow=8)
            print(f"Saved grid of {num_images} images to {output_dir}/generated_grid.png")
        else:
            for i in range(num_images):
                save_image(images[i], os.path.join(output_dir, f"generated_{i+1:04d}.png"))
            print(f"Saved {num_images} individual images to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic chest X-ray images")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained generator .pth")
    parser.add_argument("--num_images", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="samples")
    parser.add_argument("--individual", action="store_true", help="Save as individual files instead of grid")
    args = parser.parse_args()

    generate(args.model_path, args.num_images, args.output_dir, grid=not args.individual)

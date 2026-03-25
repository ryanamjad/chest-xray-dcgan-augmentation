# Chest X-Ray Data Augmentation using DCGANs

A Deep Convolutional Generative Adversarial Network (DCGAN) built in PyTorch to generate realistic synthetic chest X-ray images, addressing the critical shortage of labeled medical imaging data. The model was trained for 100 epochs on the Kaggle Chest X-Ray Pneumonia dataset (5,216 images) and successfully generated **6,400 synthetic chest X-ray images** with clinically realistic features.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Problem Statement

Medical image datasets are severely limited due to:
- **Patient privacy regulations** (HIPAA, GDPR) restricting data sharing
- **High cost of expert annotation** — radiologist labeling is expensive and time-consuming
- **Class imbalance** — rare conditions have very few examples

Standard augmentation techniques (rotation, flipping, cropping) only introduce limited diversity and cannot generate novel anatomical variations. This leads to **overfitting** and **poor generalization** in deep learning models used for disease detection.

**Solution:** Use a DCGAN to synthesize realistic chest X-ray images that augment the training data, improving model robustness without compromising patient privacy.

---

## Architecture

<p align="center">
  <img src="images/architecture.png" alt="DCGAN Architecture" width="500"/>
</p>

The DCGAN framework consists of two adversarial networks:

| Component | Architecture | Details |
|---|---|---|
| **Generator** | 4-layer ConvTranspose2d | Maps 512-dim latent vector → 256×256 RGB image |
| **Discriminator** | 4-layer Conv2d | Classifies 256×256 images as real or fake |

**Generator Network:**
```
Latent Vector (512) → ConvTranspose2d(128) → BN → ReLU
                     → ConvTranspose2d(64)  → BN → ReLU
                     → ConvTranspose2d(32)  → BN → ReLU
                     → ConvTranspose2d(3)   → Tanh → Generated Image (256×256×3)
```

**Discriminator Network:**
```
Input Image (256×256×3) → Conv2d(32)  → BN → LeakyReLU(0.2)
                        → Conv2d(64)  → BN → LeakyReLU(0.2)
                        → Conv2d(128) → BN → LeakyReLU(0.2)
                        → Conv2d(1)   → Flatten → Sigmoid → Real/Fake Probability
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework for building and training the DCGAN |
| NumPy | Numerical computing and array operations |
| Matplotlib / Seaborn | Training visualization and result plotting |
| OpenCV | Image loading and post-processing |
| Google Colab | GPU-accelerated training environment |
| Kaggle API | Dataset download and management |

---

## Dataset

**[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)** from Kaggle

- **5,216 training images** labeled as Normal or Pneumonia
- Resolution: Resized and center-cropped to **256×256 pixels**
- Normalized to **[-1, 1]** range (mean=0.5, std=0.5)

<p align="center">
  <img src="images/real_dataset_sample.png" alt="Real Dataset Samples" width="700"/>
  <br><em>Sample images from the original Chest X-Ray dataset</em>
</p>

---

## Methodology

1. **Data Preprocessing:** Images resized to 256×256, center-cropped, converted to tensors, and normalized to [-1, 1]
2. **DataLoader:** Batch size of 16 with 2 parallel workers, GPU-optimized with `pin_memory`
3. **Adversarial Training:**
   - Discriminator trained on real images (label=1) and generated images (label=0)
   - Generator trained to fool the discriminator (generated images labeled as 1)
   - **Loss function:** Binary Cross-Entropy (BCE)
   - **Optimizer:** Adam with learning rate **0.0001** and betas **(0.5, 0.999)**
4. **Training Duration:** 100 epochs on Google Colab GPU
5. **Monitoring:** Discriminator/Generator losses and real/fake confidence scores tracked per epoch

**Adversarial Loss Function:**

$$\mathcal{L}(D, G) = \mathbb{E}_{x \sim p_{data}} [\log D(x)] + \mathbb{E}_{z \sim p_z} [\log(1 - D(G(z)))]$$

---

## Results

### Training Losses
<p align="center">
  <img src="images/training_losses.png" alt="Training Losses" width="700"/>
</p>

- Discriminator loss stabilized between **0.15 - 0.35** after epoch 20
- Generator loss converged around **3.0 - 4.5**, indicating consistent image generation
- No training collapse observed — both networks maintained stable adversarial dynamics

### Discriminator Scores
<p align="center">
  <img src="images/discriminator_scores.png" alt="Discriminator Scores" width="700"/>
</p>

- **Real image score:** Consistently above **0.90** (peaked at 0.94+)
- **Fake image score:** Stabilized near **0.05 - 0.10**, showing the discriminator maintains its ability to distinguish while the generator improves

### Generated Chest X-Ray Samples (Epoch 100)
<p align="center">
  <img src="images/generated_samples.png" alt="Generated Chest X-Ray Samples" width="700"/>
  <br><em>Synthetic chest X-rays generated by the DCGAN at epoch 100</em>
</p>

**Key Observations:**
- Lung regions, rib cages, and thoracic structures are clearly visible
- Images show **diversity** across samples — no mode collapse
- Minor blur in fine vascular details (expected at 256×256 resolution)
- **6,400 synthetic images** generated over 100 epochs, more than doubling the original dataset

---

## Project Structure

```
chest-xray-dcgan-augmentation/
│
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
├── .gitignore                        # Git ignore rules
│
├── notebook/
│   └── DCGAN_Chest_XRay_Augmentation.ipynb   # Full Jupyter notebook (end-to-end)
│
├── src/
│   ├── model.py                      # Generator and Discriminator architectures
│   ├── data_preprocessing.py         # Dataset loading and transformation pipeline
│   ├── train.py                      # Training loop with CLI arguments
│   └── generate_samples.py           # Generate new images from trained model
│
├── images/
│   ├── architecture.png              # DCGAN architecture diagram
│   ├── training_losses.png           # Loss curves plot
│   ├── discriminator_scores.png      # Real vs Fake score plot
│   ├── generated_samples.png         # Generated X-ray samples
│   └── real_dataset_sample.png       # Original dataset samples
│
└── reports/
    └── Project_Report.pdf            # Detailed project report
```

---

## How to Run

### Option 1: Jupyter Notebook (Recommended)
Open the notebook directly in Google Colab for GPU-accelerated training:

```bash
# Clone the repository
git clone https://github.com/ryanamjad/chest-xray-dcgan-augmentation.git
cd chest-xray-dcgan-augmentation

# Open notebook/DCGAN_Chest_XRay_Augmentation.ipynb in Google Colab or Jupyter
```

### Option 2: Python Scripts
```bash
# Clone and install dependencies
git clone https://github.com/ryanamjad/chest-xray-dcgan-augmentation.git
cd chest-xray-dcgan-augmentation
pip install -r requirements.txt

# Download the dataset (requires Kaggle API key)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d chest_xray

# Train the model
cd src
python train.py --dataset_path ../chest_xray/chest_xray/train --epochs 100

# Generate new synthetic images from a trained model
python generate_samples.py --model_path ../generated_outputs/generator.pth --num_images 64
```

---

## Future Improvements

- **Higher resolution:** Train at 512×512 or 1024×1024 for sharper vascular detail
- **Quantitative evaluation:** Implement FID (Frechet Inception Distance) and IS (Inception Score) metrics
- **Downstream validation:** Train a pneumonia classifier on augmented vs. original data to measure accuracy improvement
- **Advanced architectures:** Compare with WGAN-GP, Progressive GAN, or StyleGAN for medical imaging
- **Conditional generation:** Generate specific pathology types (normal vs. pneumonia) using class labels

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

> **Note:** This project was developed as part of a Generative AI course. The synthetic images are intended for research and educational purposes only, not for clinical diagnosis.

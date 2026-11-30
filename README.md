# GAN

Generative Adversarial Network (GAN) implementations on MNIST handwritten digits using PyTorch.

## Overview
- **`step1.py`**: Loads and inspects real MNIST handwritten digits using `torchvision.datasets`.
- **`step2.py`**: Implements a standard GAN (Generator & Discriminator) trained on MNIST digits with periodic image generation checkpoints.
- **`step3.py`**: Implements a Conditional GAN (cGAN) generating class-conditioned digits (0–9), saves generated dataset and visual grid, and trains a CNN classifier to evaluate synthetic sample quality against real samples.

## Visual Outputs
- `fake_epoch_*.png`: Generator output progress across epochs (1, 5, 20, 50, 100).
- `fake_grid.png`: Grid of class-conditioned synthetic digits (one row per digit 0–9).

## Model & Generated Artifacts
- `G_5000.pt`: Generator model weights.
- `fake_data.pt`: Synthetic generated dataset (10,000 labeled digits).

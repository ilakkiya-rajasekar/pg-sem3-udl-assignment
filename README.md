# Representation Learning — PCA vs Autoencoders

**Group 20** | Sem 3 — Unsupervised and Deep Learning

## Overview

Comparative study of linear and non-linear dimensionality reduction on **MNIST** and **CIFAR-10** (grayscaled, 28×28). All models use a 30-dimensional latent space. Data split: 70% train / 20% validation / 10% test (stratified, fixed seed). No data leakage — all fitting on training data only.

### Task 1 — PCA

Standard and randomized PCA (30 components) + logistic regression classification.
Metrics: accuracy, macro/micro AUC, reconstruction SNR (dB).

### Task 2 — Tied-weight Linear Autoencoder

Single shared weight matrix W; decoder = Wᵀ, encoder weights normalized to unit magnitude.
Compared to PCA via cosine similarity and principal angles between the 30-D learned subspaces.

### Task 3 — Deep Autoencoders

Three architectures compared by reconstruction SNR:
- Deep convolutional AE (Conv2D encoder + Conv2DTranspose decoder, 30-D latent)
- Shallow dense AE (784 → 30 sigmoid → 784 linear)
- 3-layer dense AE (784 → 10 → 10 → 10 sigmoid encoder, mirrored decoder)

## Files

| File | Description |
|------|-------------|
| `Group-20-UDL-Assignment.ipynb` | Complete notebook with all outputs embedded |
| `Group-20-UDL-Assignment.html` | HTML export with outputs |
| `BITS_infrastructure_usage.jpg` | Screenshot of BITS virtual-lab usage |

## Data

- **MNIST** and **CIFAR-10** loaded directly from `tensorflow.keras.datasets` — no manual download needed.
- CIFAR-10 RGB images are converted to grayscale. Both datasets resized to 28×28 and intensity-normalized to [50, 200].

# HFD Experiments

This repository contains the dataset generation scripts and evaluation code for the **Handwriting Fréchet Distance (HFD)** metric experiments.

The Handwriting Fréchet Distance is a specialized metric designed to evaluate generative handwritten text models, addressing the limitations of the standard Fréchet Inception Distance (FID) on non-natural image domains.

These experiments were executed on the **Berzelius** cluster.

## Evaluated Feature Extractors & Pooling Strategy

- **TrOCR** (Domain-specific) + Mean / Max / CLS pooling
- **AttentionHTR** (Domain-specific) + Mean / Max pooling
- **DINOv3** (Modern General-purpose) + Mean / Max / CLS pooling

Our findings indicate that the **Imgur5K variant of AttentionHTR with mean pooling** provides the most consistent response.

## Evaluated Degradations

The metrics are tested against a synthetic dataset derived from the **Saint Gall** manuscripts across six controlled degradation types:

- Blur, Dilation, Erosion, Noise, Overtext, Rotation

### Dataset Overview

![Dataset overview](data/datasets.svg)

## Repository Link

The metric is available at [HFD-uu/HFD](https://github.com/HFD-uu/HFD).

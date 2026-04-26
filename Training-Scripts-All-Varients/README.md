# Training Scripts: All Variants

This directory contains historical and experimental versions of the STAKE training logic. These scripts represent the evolution of the model architecture and training hyperparameters.

## 📄 File Overview

- **`model_trainer_v5.py` to `model_trainer_v8.py`**: Earlier iterations featuring different loss functions, data augmentation strategies, or backbone configurations.
- **`model_trainer_v9.py`**: The current stable version (mirrored in the root as `train.py`).

## 🛠 Usage

While these scripts are kept for reference and reproducibility of earlier experiments, it is recommended to use the `train.py` script in the root directory for the most up-to-date implementation.

If you need to run a specific variant:
1. Ensure your data paths are updated within the script.
2. Run using: `python Training-Scripts-All-Varients/model_trainer_vX.py`

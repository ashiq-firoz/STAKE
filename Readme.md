# STAKE: Sign Language Keyframe Extraction

STAKE (Sign Language Keyframe Extraction) is a deep learning framework designed to identify and extract the most informative frames from sign language videos. It utilizes a hybrid architecture combining spatial features from various CNN backbones (ResNet, DenseNet, MobileNet, EfficientNet), semantic embeddings from CLIP, and temporal modeling via bidirectional LSTMs.

## Features
- **Multi-Backbone Support**: Evaluate performance across different architectures (ResNet50, DenseNet121, MobileNetV2, EfficientNet-B0).
- **Hybrid Feature Fusion**: Combines traditional CNN spatial features with CLIP-based semantic features.
- **Temporal Context**: Uses a 2-layer Bidirectional LSTM to capture the movement dynamics of sign language.
- **Top-K Extraction**: Automatically extracts the most relevant frames (default: Top-9).
- **Class Imbalance Handling**: Built-in calculation for positive class weighting in loss functions.

## Repository Structure
- `train.py`: Main training script for evaluating all backbone variants.
- `Keyframe_storage_9_frames.py`: Script to extract and save keyframes using a trained model.
- `ablation-study.py`: Script to perform ablation studies (e.g., measuring model complexity and performance).
- `Training-Scripts-All-Varients/`: Contains historical versions and variations of the training logic (v5-v9).
- `Videos_Cropped/`: (Download required) Directory for training/validation videos.
- `Manual_keyframes/`: (Download required) Ground truth keyframe data.
- `Model_Weights/`: (Download required) Pre-trained models.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ashiq-firoz/STAKE.git
   cd STAKE
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Data & Model Weights

The required data and pre-trained weights can be downloaded from the links below:

| Resource | Description | Download Link |
| :--- | :--- | :--- |
| **Model Weights** | Pre-trained `.pth` files for various backbones | [Google Drive Link](https://drive.google.com/drive/folders/10ovcWejiyhddBpYPZrTdv-Xv-nlOw5Bq?usp=drive_link) |
| **Manual Keyframes** | Ground truth keyframe data (CSV) | [Google Drive Link](https://docs.google.com/spreadsheets/d/1ZL7BNV0UPs1WYXRcIulaIhGL7uCj0Van/edit?usp=sharing&ouid=101232614483937064536&rtpof=true&sd=true) |
| **Videos Cropped** | Pre-processed sign language video dataset | [Google Drive Link](https://drive.google.com/drive/folders/107N3apNDEJWu_6R5LZ37TiQXdxM8sEUO?usp=sharing) |

> [!NOTE]
> Place the downloaded `Videos_Cropped` folder in the root directory and ensure `Manually_Extracted_keyframes.csv` is also in the root or correctly pointed to in `train.py`.

## Training

To train the models and evaluate different backbones, run:

```bash
python train.py
```

This will:
1. Parse the ground truth keyframes from the CSV.
2. Load the cropped videos.
3. Train four variants (ResNet50, DenseNet121, MobileNetV2, EfficientNet).
4. Save the best checkpoint for each backbone.

## Keyframe Extraction (Inference)

To extract keyframes using a trained model (e.g., DenseNet121):

1. Update the paths in `Keyframe_storage_9_frames.py`:
   - `VIDEO_ROOT`: Path to your input videos.
   - `WEIGHTS_PATH`: Path to the `.pth` file.
   - `OUTPUT_DIR`: Where to save the extracted frames.

2. Run the script:
   ```bash
   python Keyframe_storage_9_frames.py
   ```

### General Keyframe Extractor (Inference)

```bash
python Keyframe_extractor.py --model DenseNet121 --weights Model_Weights/best_DenseNet121_v9.pth --input Videos_Cropped/train/my_video.mp4
```

## 🧪 Ablation Study

To analyze model performance and compression ratios across different architectures:

```bash
python ablation-study.py
```


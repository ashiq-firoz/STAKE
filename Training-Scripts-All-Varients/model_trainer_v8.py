import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import CLIPVisionModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CONFIGURATION
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV_PATH = "Manually_Extracted_keyframes.csv"
VIDEO_DIR = "Videos_Cropped/train"

BATCH_SIZE = 1
EPOCHS = 8           # ✅ Updated to 8 epochs
LR = 1e-4
TOP_K = 9            # Fixed number of keyframes

# ==========================================
# 2. DATA PREPARATION
# ==========================================
def parse_keyframes_fixed3(row):
    keyframes = []

    for col in ['Keyframes_1', 'Keyframes_2', 'Keyframes_3']:
        if col in row and pd.notna(row[col]):
            val = str(row[col])
            if '-' in val:
                try:
                    start, end = map(int, val.split('-'))
                    selected = np.linspace(start + 1, end - 1, num=3, dtype=int)
                    keyframes.extend(selected.tolist())
                except:
                    continue

    return sorted(keyframes)


def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Video'])
    df = df[df['Video'].astype(str).str.lower() != 'nan']

    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    return train_df, val_df, test_df


# ==========================================
# 3. DATASET
# ==========================================
class SignLanguageDataset(Dataset):
    def __init__(self, df, video_dir):
        self.df = df.reset_index(drop=True)
        self.video_dir = video_dir

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_name = str(row['Video']).strip()

        folder = video_name.split('_')[0]
        video_path = os.path.join(self.video_dir, folder, f"{video_name}.mp4")

        if not os.path.exists(video_path):
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if total_frames <= 0 or fps <= 0:
            cap.release()
            return None

        # ✅ FIXED 10 FPS
        target_fps = 10
        interval = max(1, int(fps / target_fps))
        indices = list(range(0, total_frames, interval))

        frames = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()

            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (224, 224))
            else:
                frame = np.zeros((224, 224, 3), dtype=np.uint8)

            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            return None

        video_tensor = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).float() / 255.0
        video_tensor = self.normalize(video_tensor)

        # ✅ GT processing
        gt_frames = parse_keyframes_fixed3(row)

        labels = torch.zeros(len(indices))
        for gt in gt_frames:
            closest_idx = np.argmin([abs(i - gt) for i in indices])
            labels[closest_idx] = 1.0

        return video_tensor, labels


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    max_t = max(item[0].shape[0] for item in batch)

    videos, labels, masks = [], [], []

    for vid, lbl in batch:
        t = vid.shape[0]
        pad = max_t - t

        vid = F.pad(vid, (0, 0, 0, 0, 0, 0, 0, pad))
        lbl = F.pad(lbl, (0, pad))
        msk = torch.cat([torch.ones(t), torch.zeros(pad)])

        videos.append(vid)
        labels.append(lbl)
        masks.append(msk)

    return torch.stack(videos), torch.stack(labels), torch.stack(masks)


# ==========================================
# 4. MODEL DEFINITIONS
# ==========================================

# ------------------------------------------
# [COMMENTED OUT] Original ResNet50 Model
# ------------------------------------------
# class STAKE_Extractor(nn.Module):
#     def __init__(self):
#         super().__init__()
#
#         resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
#         self.backbone = nn.Sequential(*list(resnet.children())[:-1])
#
#         self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
#         for p in self.clip.parameters():
#             p.requires_grad = False
#
#         self.fc = nn.Linear(2048 + 768, 512)
#
#         self.lstm = nn.LSTM(512, 512, batch_first=True, bidirectional=True)
#
#         self.head = nn.Sequential(
#             nn.Linear(1024, 256),
#             nn.ReLU(),
#             nn.Linear(256, 1)
#         )
#
#     def forward(self, x):
#         b, t, c, h, w = x.shape
#         x = x.view(b*t, c, h, w)
#
#         with torch.no_grad():
#             cnn = self.backbone(x).view(b*t, -1)
#             clip = self.clip(pixel_values=x).pooler_output
#
#         x = torch.cat([cnn, clip], dim=1)
#         x = self.fc(x)
#         x = x.view(b, t, -1)
#
#         x, _ = self.lstm(x)
#         x = self.head(x)
#
#         return x.squeeze(-1)


# ------------------------------------------
# Variant 1: DenseNet121 Backbone
# CNN feature dim: 1024
# ------------------------------------------
class STAKE_DenseNet121(nn.Module):
    def __init__(self):
        super().__init__()

        densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        # Remove classifier; keep features block → outputs (B, 1024, 7, 7)
        self.backbone = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # → (B, 1024, 1, 1)

        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False

        # DenseNet121 outputs 1024-dim features; CLIP outputs 768-dim
        self.fc = nn.Linear(1024 + 768, 512)

        self.lstm = nn.LSTM(512, 512, batch_first=True, bidirectional=True)

        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        with torch.no_grad():
            feat_map = self.backbone(x_flat)         # (B*T, 1024, 7, 7)
            cnn = self.pool(feat_map).view(b * t, -1) # (B*T, 1024)
            clip = self.clip(pixel_values=x_flat).pooler_output  # (B*T, 768)

        fused = torch.cat([cnn, clip], dim=1)         # (B*T, 1792)
        fused = self.fc(fused)                         # (B*T, 512)
        fused = fused.view(b, t, -1)                  # (B, T, 512)

        out, _ = self.lstm(fused)                     # (B, T, 1024)
        out = self.head(out)                          # (B, T, 1)

        return out.squeeze(-1)                        # (B, T)


# ------------------------------------------
# Variant 2: MobileNetV2 Backbone
# CNN feature dim: 1280
# ------------------------------------------
class STAKE_MobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()

        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # features outputs (B, 1280, 7, 7)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))      # → (B, 1280, 1, 1)

        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False

        # MobileNetV2 outputs 1280-dim; CLIP outputs 768-dim
        self.fc = nn.Linear(1280 + 768, 512)

        self.lstm = nn.LSTM(512, 512, batch_first=True, bidirectional=True)

        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        with torch.no_grad():
            feat_map = self.backbone(x_flat)          # (B*T, 1280, 7, 7)
            cnn = self.pool(feat_map).view(b * t, -1) # (B*T, 1280)
            clip = self.clip(pixel_values=x_flat).pooler_output  # (B*T, 768)

        fused = torch.cat([cnn, clip], dim=1)         # (B*T, 2048)
        fused = self.fc(fused)                         # (B*T, 512)
        fused = fused.view(b, t, -1)                  # (B, T, 512)

        out, _ = self.lstm(fused)                     # (B, T, 1024)
        out = self.head(out)                          # (B, T, 1)

        return out.squeeze(-1)                        # (B, T)


# ------------------------------------------
# Variant 3: EfficientNet-B0 Backbone
# CNN feature dim: 1280
# ------------------------------------------
class STAKE_EfficientNet(nn.Module):
    def __init__(self):
        super().__init__()

        efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # features outputs (B, 1280, 7, 7)
        self.backbone = efficientnet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))      # → (B, 1280, 1, 1)

        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False

        # EfficientNet-B0 outputs 1280-dim; CLIP outputs 768-dim
        self.fc = nn.Linear(1280 + 768, 512)

        self.lstm = nn.LSTM(512, 512, batch_first=True, bidirectional=True)

        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        with torch.no_grad():
            feat_map = self.backbone(x_flat)          # (B*T, 1280, 7, 7)
            cnn = self.pool(feat_map).view(b * t, -1) # (B*T, 1280)
            clip = self.clip(pixel_values=x_flat).pooler_output  # (B*T, 768)

        fused = torch.cat([cnn, clip], dim=1)         # (B*T, 2048)
        fused = self.fc(fused)                         # (B*T, 512)
        fused = fused.view(b, t, -1)                  # (B, T, 512)

        out, _ = self.lstm(fused)                     # (B, T, 1024)
        out = self.head(out)                          # (B, T, 1)

        return out.squeeze(-1)                        # (B, T)


# ==========================================
# 5. TRAIN
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for batch in tqdm(loader):
        if batch is None:
            continue

        videos, labels, masks = batch
        videos, labels, masks = videos.to(DEVICE), labels.to(DEVICE), masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(videos)

        loss = criterion(outputs, labels)
        loss = (loss * masks).sum() / masks.sum()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ==========================================
# 6. EVALUATION
# ==========================================
def evaluate(model, loader):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue

            videos, labels, masks = batch
            videos = videos.to(DEVICE)

            outputs = model(videos)
            probs = torch.sigmoid(outputs).cpu()

            for b in range(videos.size(0)):
                probs_b = probs[b].numpy()
                labels_b = labels[b].numpy()

                pred_idx = np.argsort(probs_b)[-TOP_K:]

                pred_bin = np.zeros_like(probs_b)
                pred_bin[pred_idx] = 1

                all_preds.extend(pred_bin.tolist())
                all_labels.extend(labels_b.tolist())

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec  = recall_score(all_labels, all_preds, zero_division=0)
    f1   = f1_score(all_labels, all_preds, zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)

    return acc, prec, rec, f1, cm


# ==========================================
# 7. TRAINING LOOP WITH BEST-MODEL SAVING
# ==========================================
def train_model(model_name, model_class, train_loader, val_loader):
    """
    Instantiates, trains, and saves the best checkpoint for a given backbone.
    Best model is selected by highest F1 score (ties broken by accuracy).
    """
    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    model     = model_class().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss(reduction='none')

    best_f1       = -1.0
    best_acc      = -1.0
    best_epoch    = -1
    save_path     = f"best_{model_name}.pth"

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        acc, prec, rec, f1, cm = evaluate(model, val_loader)

        print(f"\n[{model_name}] Epoch {epoch + 1}/{EPOCHS}")
        print(f"  Loss   : {loss:.4f}")
        print(f"  Acc    : {acc:.4f} | Prec: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("  Confusion Matrix:")
        print(cm)

        # ✅ Save best model based on F1 score (ties broken by accuracy)
        if f1 > best_f1 or (f1 == best_f1 and acc > best_acc):
            best_f1    = f1
            best_acc   = acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ New best saved → {save_path}  (F1={best_f1:.4f}, Acc={best_acc:.4f})")

    print(f"\n[{model_name}] Training complete.")
    print(f"  Best checkpoint: epoch {best_epoch}  |  F1={best_f1:.4f}  |  Acc={best_acc:.4f}")
    print(f"  Saved to: {save_path}")

    return best_f1, best_acc


# ==========================================
# 8. MAIN
# ==========================================
if __name__ == "__main__":
    train_df, val_df, test_df = prepare_data(CSV_PATH)

    train_loader = DataLoader(
        SignLanguageDataset(train_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        SignLanguageDataset(val_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    # ✅ Registry of all 3 backbone variants to train sequentially
    backbone_registry = [
        ("DenseNet121",  STAKE_DenseNet121),
        ("MobileNetV2",  STAKE_MobileNetV2),
        ("EfficientNet", STAKE_EfficientNet),
    ]

    results = {}
    for model_name, model_class in backbone_registry:
        best_f1, best_acc = train_model(
            model_name, model_class, train_loader, val_loader
        )
        results[model_name] = {"f1": best_f1, "acc": best_acc}

    # ==========================================
    # Summary across all backbones
    # ==========================================
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY — Best Validation Scores per Backbone")
    print(f"{'='*60}")
    print(f"{'Backbone':<18} {'F1':>8} {'Accuracy':>10}")
    print("-" * 40)
    for name, scores in results.items():
        print(f"{name:<18} {scores['f1']:>8.4f} {scores['acc']:>10.4f}")

    overall_best = max(results, key=lambda k: (results[k]['f1'], results[k]['acc']))
    print(f"\n🏆 Best overall backbone: {overall_best}  "
          f"(F1={results[overall_best]['f1']:.4f}, "
          f"Acc={results[overall_best]['acc']:.4f})")
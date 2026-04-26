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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_absolute_error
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
EPOCHS = 8
LR = 1e-4
TOP_K = 9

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
    val_df, test_df   = train_test_split(temp_df, test_size=0.5, random_state=42)
    return train_df, val_df, test_df


# ==========================================
# 3. DATASET
# ==========================================
class SignLanguageDataset(Dataset):
    def __init__(self, df, video_dir):
        self.df        = df.reset_index(drop=True)
        self.video_dir = video_dir
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row        = self.df.iloc[idx]
        video_name = str(row['Video']).strip()
        folder     = video_name.split('_')[0]
        video_path = os.path.join(self.video_dir, folder, f"{video_name}.mp4")

        if not os.path.exists(video_path):
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS)

        if total_frames <= 0 or fps <= 0:
            cap.release()
            return None

        target_fps = 10
        interval   = max(1, int(fps / target_fps))
        indices    = list(range(0, total_frames, interval))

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

        gt_frames = parse_keyframes_fixed3(row)
        labels    = torch.zeros(len(indices))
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
        t   = vid.shape[0]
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
# Backbone base: shared LSTM + head
# ------------------------------------------
class _STAKEBase(nn.Module):
    """
    Shared temporal + head logic. Subclasses set:
        self.backbone  – spatial feature extractor
        self.pool      – AdaptiveAvgPool2d((1,1))  (if needed)
        self.cnn_dim   – int, output channels of backbone
    """
    def __init__(self, cnn_dim: int):
        super().__init__()
        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False

        self.fc   = nn.Linear(cnn_dim + 768, 512)
        self.drop = nn.Dropout(p=0.3)
        self.lstm = nn.LSTM(512, 512, batch_first=True, bidirectional=True, num_layers=2, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 1)
        )

    def _extract_cnn(self, x_flat):
        """Override in subclass to return (B*T, cnn_dim) tensor."""
        raise NotImplementedError

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        with torch.no_grad():
            cnn  = self._extract_cnn(x_flat)                        # (B*T, cnn_dim)
            clip = self.clip(pixel_values=x_flat).pooler_output      # (B*T, 768)

        fused = torch.cat([cnn, clip], dim=1)                        # (B*T, cnn_dim+768)
        fused = self.drop(F.relu(self.fc(fused)))                    # (B*T, 512)
        fused = fused.view(b, t, -1)                                 # (B, T, 512)

        out, _ = self.lstm(fused)                                    # (B, T, 1024)
        out    = self.head(out)                                       # (B, T, 1)
        return out.squeeze(-1)                                        # (B, T)


# ------------------------------------------
# ResNet50  (2048-dim)
# ------------------------------------------
class STAKE_ResNet50(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=2048)
        resnet        = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # outputs (B, 2048, 1, 1)

    def _extract_cnn(self, x_flat):
        return self.backbone(x_flat).view(x_flat.size(0), -1)


# ------------------------------------------
# DenseNet121  (1024-dim)
# ------------------------------------------
class STAKE_DenseNet121(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1024)
        densenet      = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        self.backbone = densenet.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)


# ------------------------------------------
# MobileNetV2  (1280-dim)
# ------------------------------------------
class STAKE_MobileNetV2(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1280)
        mobilenet     = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.backbone = mobilenet.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)


# ------------------------------------------
# EfficientNet-B0  (1280-dim)
# ------------------------------------------
class STAKE_EfficientNet(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1280)
        efficientnet  = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        self.backbone = efficientnet.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)


# ==========================================
# 5. COMPUTE CLASS-IMBALANCE WEIGHT
# ==========================================
def compute_pos_weight(loader, max_batches=200):
    """
    Scan up to `max_batches` from the train loader to estimate
    the ratio  #negatives / #positives  for use in BCEWithLogitsLoss.
    Falls back to a safe default of 5.0 if no positives are found.
    """
    n_pos = n_neg = 0
    for i, batch in enumerate(loader):
        if batch is None:
            continue
        _, labels, masks = batch
        valid = labels[masks.bool()]
        n_pos += (valid == 1).sum().item()
        n_neg += (valid == 0).sum().item()
        if i >= max_batches:
            break

    if n_pos == 0:
        print("  [WARNING] No positive labels found for pos_weight; defaulting to 5.0")
        return torch.tensor([5.0])

    ratio = n_neg / n_pos
    print(f"  [pos_weight] neg={n_neg:,}  pos={n_pos:,}  ratio={ratio:.2f}")
    return torch.tensor([ratio])


# ==========================================
# 6. TRAIN ONE EPOCH  (with per-batch tqdm)
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss  = 0.0
    valid_steps = 0

    pbar = tqdm(loader, desc="  train", leave=False, dynamic_ncols=True)
    for batch in pbar:
        if batch is None:
            continue

        videos, labels, masks = batch
        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)
        masks  = masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(videos)

        loss = criterion(outputs, labels)
        loss = (loss * masks).sum() / masks.sum()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss  += loss.item()
        valid_steps += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(valid_steps, 1)


# ==========================================
# 7. EVALUATE  (val loss + metrics)
# ==========================================
def evaluate(model, loader, criterion):
    model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []
    total_loss  = 0.0
    valid_steps = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc="  val  ", leave=False, dynamic_ncols=True)
        for batch in pbar:
            if batch is None:
                continue

            videos, labels, masks = batch
            videos_d = videos.to(DEVICE)
            labels_d = labels.to(DEVICE)
            masks_d  = masks.to(DEVICE)

            outputs = model(videos_d)

            loss = criterion(outputs, labels_d)
            loss = (loss * masks_d).sum() / masks_d.sum()
            total_loss  += loss.item()
            valid_steps += 1

            probs = torch.sigmoid(outputs).cpu()

            for b in range(videos.size(0)):
                probs_b  = probs[b].numpy()
                labels_b = labels[b].numpy()

                pred_idx = np.argsort(probs_b)[-TOP_K:]
                pred_bin = np.zeros_like(probs_b)
                pred_bin[pred_idx] = 1

                all_preds.extend(pred_bin.tolist())
                all_labels.extend(labels_b.tolist())
                all_probs.extend(probs_b.tolist())

    val_loss = total_loss / max(valid_steps, 1)
    acc      = accuracy_score(all_labels, all_preds)
    prec     = precision_score(all_labels, all_preds, zero_division=0)
    rec      = recall_score(all_labels, all_preds, zero_division=0)
    f1       = f1_score(all_labels, all_preds, zero_division=0)
    mae      = mean_absolute_error(all_labels, all_probs)
    cm       = confusion_matrix(all_labels, all_preds)

    return val_loss, acc, prec, rec, f1, mae, cm


# ==========================================
# 8. TRAINING LOOP WITH BEST-MODEL SAVING
# ==========================================
def calculate_compression_ratio(model):
    """
    Calculate compression ratio: ratio of uncompressed model params/size 
    vs the combined feature extraction (backbone + CLIP + head).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Compression ratio = total params / trainable params (since CLIP is frozen)
    compression_ratio = total_params / max(trainable_params, 1) if trainable_params > 0 else 1.0
    return compression_ratio


def train_model(model_name, model_class, train_loader, val_loader, pos_weight):
    print(f"\n{'='*65}")
    print(f"  Training: {model_name}")
    print(f"{'='*65}")

    model     = model_class().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2, verbose=True
    )
    criterion = nn.BCEWithLogitsLoss(
        reduction='none',
        pos_weight=pos_weight.to(DEVICE)
    )

    # Calculate compression ratio
    compression_ratio = calculate_compression_ratio(model)
    print(f"  Model compression ratio: {compression_ratio:.2f}x")

    best_f1    = -1.0
    best_acc   = -1.0
    best_mae   = 1.0
    best_epoch = -1
    save_path  = f"best_{model_name}_v9.pth"

    # Per-epoch history for pretty printing
    history = []

    epoch_bar = tqdm(range(EPOCHS), desc=f"  {model_name} epochs", dynamic_ncols=True)
    for epoch in epoch_bar:

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, acc, prec, rec, f1, mae, cm = evaluate(model, val_loader, criterion)

        scheduler.step(f1)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "acc": acc,
            "prec": prec,
            "rec": rec,
            "f1": f1,
            "mae": mae
        })

        # Pretty per-epoch summary
        star = ""
        if f1 > best_f1 or (f1 == best_f1 and acc > best_acc):
            best_f1    = f1
            best_acc   = acc
            best_mae   = mae
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
            star = "  ✅ best"

        epoch_bar.write(
            f"  [{model_name}] Epoch {epoch+1:02d}/{EPOCHS}"
            f"  train_loss={train_loss:.4f}"
            f"  val_loss={val_loss:.4f}"
            f"  F1={f1:.4f}"
            f"  Acc={acc:.4f}"
            f"  MAE={mae:.4f}"
            f"  Prec={prec:.4f}"
            f"  Rec={rec:.4f}"
            f"{star}"
        )

    # Final summary for this backbone
    print(f"\n  {'─'*70}")
    print(f"  {model_name}  –  training complete")
    print(f"  Best checkpoint : epoch {best_epoch}")
    print(f"  Metrics : F1={best_f1:.4f}  |  Acc={best_acc:.4f}  |  MAE={best_mae:.4f}  |  Compression={compression_ratio:.2f}x")
    print(f"  Saved to        : {save_path}")
    print(f"\n  Epoch  TrainLoss  ValLoss    F1      Acc     MAE")
    print(f"  {'─'*52}")
    for h in history:
        mark = " <-- best" if h["epoch"] == best_epoch else ""
        print(
            f"  {h['epoch']:>5d}  {h['train_loss']:>9.4f}  {h['val_loss']:>8.4f}"
            f"  {h['f1']:>7.4f}  {h['acc']:>7.4f}  {h['mae']:>7.4f}{mark}"
        )

    return best_f1, best_acc, best_mae, compression_ratio


# ==========================================
# 9. MAIN
# ==========================================
if __name__ == "__main__":
    train_df, val_df, test_df = prepare_data(CSV_PATH)

    train_loader = DataLoader(
        SignLanguageDataset(train_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn
    )
    val_loader = DataLoader(
        SignLanguageDataset(val_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    # ✅ Compute pos_weight once from training data
    print("\nComputing class imbalance weight from training set...")
    pos_weight = compute_pos_weight(train_loader)

    backbone_registry = [
        ("ResNet50",     STAKE_ResNet50),
        ("DenseNet121",  STAKE_DenseNet121),
        ("MobileNetV2",  STAKE_MobileNetV2),
        ("EfficientNet", STAKE_EfficientNet),
    ]

    results = {}
    for model_name, model_class in backbone_registry:
        best_f1, best_acc, best_mae, compression_ratio = train_model(
            model_name, model_class, train_loader, val_loader, pos_weight
        )
        results[model_name] = {
            "f1": best_f1, 
            "acc": best_acc, 
            "mae": best_mae,
            "compression_ratio": compression_ratio
        }

    # ==========================================
    # Final cross-backbone summary
    # ==========================================
    print(f"\n{'='*90}")
    print("  FINAL SUMMARY — Best Validation Scores per Backbone")
    print(f"{'='*90}")
    print(f"  {'Backbone':<18} {'F1':>8} {'Accuracy':>10} {'MAE':>8} {'Compression':>12}")
    print(f"  {'─'*70}")
    for name, scores in results.items():
        print(
            f"  {name:<18} {scores['f1']:>8.4f} {scores['acc']:>10.4f} "
            f"{scores['mae']:>8.4f} {scores['compression_ratio']:>12.2f}x"
        )

    overall_best = max(results, key=lambda k: (results[k]['f1'], results[k]['acc']))
    print(
        f"\n  Best overall backbone : {overall_best}\n"
        f"  F1={results[overall_best]['f1']:.4f}  |  "
        f"  Acc={results[overall_best]['acc']:.4f}  |  "
        f"  MAE={results[overall_best]['mae']:.4f}  |  "
        f"  Compression={results[overall_best]['compression_ratio']:.2f}x"
    )
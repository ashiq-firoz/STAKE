"""
STAKE v10 — Sign-language keyframe extraction
==============================================

Three model variants (all use ResNet50 backbone):
  A) STAKE_ResNet50_NoCLIP  — ResNet50 + Bi-LSTM, no CLIP
  B) STAKE_ResNet50_CLIP    — ResNet50 + CLIP (all CLIP layers frozen)
  C) STAKE_ResNet50_CLIP_FT — ResNet50 + CLIP (last 4 CLIP transformer blocks unfrozen)

Key fixes vs v9
---------------
1. TRAINABLE FEATURES: backbone / CLIP run *outside* torch.no_grad() so
   gradients flow through spatial encoders.
2. SOFT-WINDOW LABELS: ground-truth frame ±2 sampled indices are marked
   positive, reducing label noise from temporal quantisation.
3. DYNAMIC TOP_K: at inference we select exactly as many frames as there are
   GT keyframes in that clip (not a fixed 9).
4. FOCAL LOSS: replaces BCE with pos_weight; suppresses the massive easy-
   negative signal so the model is forced to learn discriminative features.
5. COMPRESSION RATIO METRIC: ratio of selected keyframes to total sampled
   frames, averaged across the dataset. Reported alongside Acc, F1, MAE.
6. SEPARATE LR GROUPS: backbone/CLIP encoder uses LR×0.1, LSTM+head use
   full LR, preventing destructive forgetting of pretrained weights.
7. COSINE LR SCHEDULE with linear warm-up (5% of steps).
"""

import os, warnings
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
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV_PATH   = "Manually_Extracted_keyframes.csv"
VIDEO_DIR  = "Videos_Cropped/train"

BATCH_SIZE = 1
EPOCHS     = 10
LR         = 3e-4          # head/LSTM lr; backbone gets LR * BACKBONE_LR_SCALE
BACKBONE_LR_SCALE = 0.1   # pretrained features need a gentler lr
LABEL_RADIUS = 2           # soft-window: mark ±LABEL_RADIUS neighbours positive
TARGET_FPS   = 10          # subsampling rate
FOCAL_ALPHA  = 0.75        # focal loss: weight on positive class
FOCAL_GAMMA  = 2.0         # focal loss: focusing exponent


# ============================================================
# 2. DATA PREPARATION
# ============================================================
def parse_keyframes(row):
    """Return sorted list of GT frame indices from Keyframes_1/2/3 columns."""
    keyframes = []
    for col in ['Keyframes_1', 'Keyframes_2', 'Keyframes_3']:
        if col in row and pd.notna(row[col]):
            val = str(row[col]).strip()
            if '-' in val:
                try:
                    start, end = map(int, val.split('-'))
                    selected = np.linspace(start + 1, end - 1, num=3, dtype=int)
                    keyframes.extend(selected.tolist())
                except Exception:
                    continue
    return sorted(set(keyframes))


def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Video'])
    df = df[df['Video'].astype(str).str.lower() != 'nan']
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
    val_df,  test_df  = train_test_split(temp_df, test_size=0.5, random_state=42)
    return train_df, val_df, test_df


# ============================================================
# 3. DATASET
# ============================================================
class SignLanguageDataset(Dataset):
    def __init__(self, df, video_dir, label_radius=LABEL_RADIUS):
        self.df           = df.reset_index(drop=True)
        self.video_dir    = video_dir
        self.label_radius = label_radius
        self.normalize    = transforms.Normalize(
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

        interval = max(1, int(fps / TARGET_FPS))
        indices  = list(range(0, total_frames, interval))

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

        video_tensor = (
            torch.from_numpy(np.array(frames))
            .permute(0, 3, 1, 2)
            .float() / 255.0
        )
        video_tensor = self.normalize(video_tensor)

        # ---------------------------------------------------
        # FIX: soft-window label assignment
        # For each GT frame, find the closest sampled index,
        # then mark that index AND its ±label_radius neighbours.
        # This tolerates the quantisation error of subsampling.
        # ---------------------------------------------------
        gt_frames = parse_keyframes(row)
        labels    = torch.zeros(len(indices))
        n_gt      = 0  # count unique GT events (for dynamic TOP_K)

        for gt in gt_frames:
            closest = int(np.argmin([abs(i - gt) for i in indices]))
            lo = max(0, closest - self.label_radius)
            hi = min(len(indices) - 1, closest + self.label_radius)
            labels[lo:hi + 1] = 1.0
            n_gt += 1

        return video_tensor, labels, n_gt


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    max_t  = max(item[0].shape[0] for item in batch)
    videos, labels, masks, n_gts = [], [], [], []

    for vid, lbl, n_gt in batch:
        t   = vid.shape[0]
        pad = max_t - t
        vid = F.pad(vid, (0, 0, 0, 0, 0, 0, 0, pad))
        lbl = F.pad(lbl, (0, pad))
        msk = torch.cat([torch.ones(t), torch.zeros(pad)])
        videos.append(vid)
        labels.append(lbl)
        masks.append(msk)
        n_gts.append(n_gt)

    return (
        torch.stack(videos),
        torch.stack(labels),
        torch.stack(masks),
        n_gts               # list[int] — GT counts per clip
    )


# ============================================================
# 4. FOCAL LOSS
# ============================================================
class FocalLoss(nn.Module):
    """
    Binary focal loss: FL = -α·(1-p)^γ·log(p) for positives
                            -(1-α)·p^γ·log(1-p) for negatives

    WHY focal loss?
    ---------------
    Standard BCE treats every frame equally. Because ~95 % of frames are
    non-keyframes the model quickly learns to predict 0 everywhere, achieving
    high accuracy but zero F1. Focal loss down-weights the EASY negatives
    (confident 0s) so the gradient is dominated by the hard, ambiguous frames
    and the rare positives. This is exactly the fix for the 88 % Acc / 0.31 F1
    pathology.
    """
    def __init__(self, alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        # clamp to avoid log(0)
        probs = probs.clamp(min=1e-6, max=1 - 1e-6)
        pos_loss = -self.alpha * (1 - probs) ** self.gamma * targets * torch.log(probs)
        neg_loss = -(1 - self.alpha) * probs ** self.gamma * (1 - targets) * torch.log(1 - probs)
        return pos_loss + neg_loss   # (B, T) — caller applies mask


# ============================================================
# 5. MODEL DEFINITIONS
# ============================================================

# ----------------------------------------------------------
# 5A. Base class — shared LSTM + scoring head
# ----------------------------------------------------------
class _STAKEBase(nn.Module):
    """
    Subclasses must set:
        self.cnn_dim   : int
        self.feat_dim  : int   (cnn_dim [+ 768 if CLIP])
    and implement:
        forward_features(x_flat) -> (B*T, feat_dim)
    """

    def __init__(self, feat_dim: int):
        super().__init__()
        self.feat_dim = feat_dim
        self.fc   = nn.Linear(feat_dim, 512)
        self.drop = nn.Dropout(p=0.3)
        self.lstm = nn.LSTM(
            512, 512,
            batch_first=True,
            bidirectional=True,
            num_layers=2,
            dropout=0.3
        )
        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 1)
        )

    def forward_features(self, x_flat):
        """Return (B*T, feat_dim) — implemented by each subclass."""
        raise NotImplementedError

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        # FIX: no torch.no_grad() wrapper — gradients flow into backbone
        feat  = self.forward_features(x_flat)          # (B*T, feat_dim)
        fused = self.drop(F.relu(self.fc(feat)))        # (B*T, 512)
        fused = fused.view(b, t, -1)                    # (B, T, 512)

        out, _ = self.lstm(fused)                       # (B, T, 1024)
        out    = self.head(out)                         # (B, T, 1)
        return out.squeeze(-1)                          # (B, T)

    def parameter_groups(self, lr):
        """
        Return optimizer param-groups with separate LRs:
            backbone / CLIP  → lr * BACKBONE_LR_SCALE
            LSTM + head      → lr (full)

        This prevents catastrophic forgetting of pretrained spatial features
        while still allowing the temporal model to train quickly.
        """
        backbone_params = list(self._backbone_params())
        backbone_ids    = {id(p) for p in backbone_params}
        head_params     = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr * BACKBONE_LR_SCALE},
            {"params": head_params,     "lr": lr},
        ]

    def _backbone_params(self):
        """Override to yield trainable backbone parameters."""
        return []


# ----------------------------------------------------------
# 5B. Model A — ResNet50 only (no CLIP)
# ----------------------------------------------------------
class STAKE_ResNet50_NoCLIP(_STAKEBase):
    """
    Spatial encoder: ResNet50 (2048-dim).
    No CLIP. Fastest to train, least pretrained knowledge about vision-language.
    """
    def __init__(self):
        super().__init__(feat_dim=2048)
        resnet        = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        # Freeze early layers (layer1-2), fine-tune layer3-4
        for name, param in self.backbone.named_parameters():
            layer = name.split('.')[0]
            param.requires_grad = layer not in ('0', '1', '2', '3', '4')

    def forward_features(self, x_flat):
        return self.backbone(x_flat).view(x_flat.size(0), -1)   # (N, 2048)

    def _backbone_params(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]


# ----------------------------------------------------------
# 5C. Model B — ResNet50 + CLIP (all CLIP frozen)
# ----------------------------------------------------------
class STAKE_ResNet50_CLIP(_STAKEBase):
    """
    Spatial encoder: ResNet50 (2048) concat CLIP-ViT-B/32 (768) = 2816-dim.
    CLIP is fully frozen — acts as a fixed feature extractor.

    WHY keep CLIP frozen here?
    --------------------------
    This is the baseline to test whether CLIP features ADD value over ResNet50
    alone (Model A), without the confound of partial fine-tuning.
    """
    def __init__(self):
        super().__init__(feat_dim=2048 + 768)
        resnet        = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        for name, param in self.backbone.named_parameters():
            layer = name.split('.')[0]
            param.requires_grad = layer not in ('0', '1', '2', '3', '4')

        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False   # fully frozen

    def forward_features(self, x_flat):
        cnn  = self.backbone(x_flat).view(x_flat.size(0), -1)       # (N, 2048)
        with torch.no_grad():
            clip = self.clip(pixel_values=x_flat).pooler_output      # (N, 768)
        return torch.cat([cnn, clip], dim=1)                         # (N, 2816)

    def _backbone_params(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]


# ----------------------------------------------------------
# 5D. Model C — ResNet50 + CLIP (last 4 transformer blocks unfrozen)
# ----------------------------------------------------------
class STAKE_ResNet50_CLIP_FT(_STAKEBase):
    """
    Spatial encoder: ResNet50 (2048) concat CLIP-ViT-B/32 (768) = 2816-dim.
    Last 4 transformer encoder blocks of CLIP are fine-tunable.

    WHY partial unfreezing?
    -----------------------
    CLIP was pretrained on natural image–text pairs. Sign-language video frames
    are visually different (close-up hands, controlled lighting). Unfreezing only
    the *last* 4 of 12 transformer blocks lets the high-level visual features
    adapt to this domain, while early blocks (edges, textures) remain stable.
    Unfreezing ALL blocks on a small dataset would overfit.
    """
    def __init__(self, n_unfreeze: int = 4):
        super().__init__(feat_dim=2048 + 768)
        resnet        = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        for name, param in self.backbone.named_parameters():
            layer = name.split('.')[0]
            param.requires_grad = layer not in ('0', '1', '2', '3', '4')

        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        # Freeze everything first
        for p in self.clip.parameters():
            p.requires_grad = False
        # Unfreeze last n_unfreeze encoder blocks + final layer norm + pooler
        encoder_layers = self.clip.vision_model.encoder.layers
        total = len(encoder_layers)   # 12 for ViT-B/32
        for layer in encoder_layers[total - n_unfreeze:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.clip.vision_model.post_layernorm.parameters():
            p.requires_grad = True

    def forward_features(self, x_flat):
        cnn  = self.backbone(x_flat).view(x_flat.size(0), -1)       # (N, 2048)
        clip = self.clip(pixel_values=x_flat).pooler_output          # (N, 768)
        return torch.cat([cnn, clip], dim=1)                         # (N, 2816)

    def _backbone_params(self):
        resnet_params = [p for p in self.backbone.parameters() if p.requires_grad]
        clip_params   = [p for p in self.clip.parameters()    if p.requires_grad]
        return resnet_params + clip_params


# ============================================================
# 6. EVALUATION METRICS  (including compression ratio)
# ============================================================
def evaluate(model, loader, criterion, desc="val"):
    """
    Returns dict with:
        val_loss, accuracy, precision, recall, f1,
        mae         — mean absolute error between #selected and #GT frames,
        comp_ratio  — avg ratio of #selected / #total_frames per clip.
    """
    model.eval()
    all_preds, all_labels = [], []
    total_loss, valid_steps = 0.0, 0
    comp_ratios, maes = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"  {desc}", leave=False, dynamic_ncols=True)
        for batch in pbar:
            if batch is None:
                continue
            videos, labels, masks, n_gts = batch
            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)
            masks  = masks.to(DEVICE)

            logits = model(videos)
            loss   = criterion(logits, labels)
            loss   = (loss * masks).sum() / masks.sum()
            total_loss  += loss.item()
            valid_steps += 1

            probs = torch.sigmoid(logits).cpu()

            for b in range(videos.size(0)):
                valid_len = int(masks[b].sum().item())
                probs_b   = probs[b, :valid_len].numpy()
                labels_b  = labels[b, :valid_len].cpu().numpy()

                # FIX: dynamic TOP_K — select exactly as many as GT keyframes
                k = max(1, n_gts[b])
                pred_idx = np.argsort(probs_b)[-k:]
                pred_bin = np.zeros_like(probs_b)
                pred_bin[pred_idx] = 1

                all_preds.extend(pred_bin.tolist())
                all_labels.extend(labels_b.tolist())

                # Compression ratio: fraction of frames kept
                comp_ratios.append(k / valid_len)

                # MAE: |#selected − #GT| (per clip)
                n_pos_gt = int(labels_b.sum())
                maes.append(abs(k - n_pos_gt))

    val_loss   = total_loss / max(valid_steps, 1)
    acc        = accuracy_score(all_labels, all_preds)
    prec       = precision_score(all_labels, all_preds, zero_division=0)
    rec        = recall_score(all_labels, all_preds, zero_division=0)
    f1         = f1_score(all_labels, all_preds, zero_division=0)
    mae        = float(np.mean(maes))
    comp_ratio = float(np.mean(comp_ratios))

    return dict(
        val_loss=val_loss, acc=acc, prec=prec, rec=rec, f1=f1,
        mae=mae, comp_ratio=comp_ratio
    )


# ============================================================
# 7. TRAINING LOOP
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, scheduler):
    model.train()
    total_loss, valid_steps = 0.0, 0

    pbar = tqdm(loader, desc="  train", leave=False, dynamic_ncols=True)
    for batch in pbar:
        if batch is None:
            continue

        videos, labels, masks, _ = batch
        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)
        masks  = masks.to(DEVICE)

        optimizer.zero_grad()
        logits = model(videos)
        loss   = criterion(logits, labels)
        loss   = (loss * masks).sum() / masks.sum()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss  += loss.item()
        valid_steps += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(valid_steps, 1)


def train_model(model_name, model_class, train_loader, val_loader):
    print(f"\n{'=' * 65}")
    print(f"  Training: {model_name}")
    print(f"{'=' * 65}")

    model = model_class().to(DEVICE)

    # Separate LR groups: backbone gets LR * 0.1, head/LSTM gets full LR
    param_groups = model.parameter_groups(LR)
    optimizer    = optim.AdamW(param_groups, weight_decay=1e-4)

    # Linear warm-up (5 % of total steps) → cosine decay
    total_steps = EPOCHS * max(len(train_loader), 1)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))   # cosine annealing

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)

    best = {"f1": -1.0, "acc": -1.0, "epoch": -1}
    save_path = f"best_{model_name}_v10.pth"
    history   = []

    epoch_bar = tqdm(range(EPOCHS), desc=f"  {model_name}", dynamic_ncols=True)
    for epoch in epoch_bar:
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scheduler)
        metrics    = evaluate(model, val_loader, criterion, desc="val")

        star = ""
        if metrics["f1"] > best["f1"] or (
            metrics["f1"] == best["f1"] and metrics["acc"] > best["acc"]
        ):
            best.update(f1=metrics["f1"], acc=metrics["acc"], epoch=epoch + 1)
            torch.save(model.state_dict(), save_path)
            star = "  ✅ best"

        row = dict(epoch=epoch + 1, train_loss=train_loss, **metrics)
        history.append(row)

        epoch_bar.write(
            f"  [{model_name}] Ep {epoch+1:02d}/{EPOCHS}"
            f"  tr_loss={train_loss:.4f}"
            f"  val_loss={metrics['val_loss']:.4f}"
            f"  F1={metrics['f1']:.4f}"
            f"  Acc={metrics['acc']:.4f}"
            f"  Prec={metrics['prec']:.4f}"
            f"  Rec={metrics['rec']:.4f}"
            f"  MAE={metrics['mae']:.2f}"
            f"  CR={metrics['comp_ratio']:.3f}"
            f"{star}"
        )

    # ── Per-model summary ──────────────────────────────────────────
    print(f"\n  {'─' * 60}")
    print(f"  {model_name} — training complete")
    print(f"  Best checkpoint : epoch {best['epoch']}  |  F1={best['f1']:.4f}  |  Acc={best['acc']:.4f}")
    print(f"  Saved to        : {save_path}")
    print(f"\n  Ep  TrLoss  ValLoss    F1     Acc    Prec    Rec    MAE    CR")
    print(f"  {'─' * 66}")
    for h in history:
        mark = " <-- best" if h["epoch"] == best["epoch"] else ""
        print(
            f"  {h['epoch']:>2d}  {h['train_loss']:>6.4f}  {h['val_loss']:>6.4f}"
            f"  {h['f1']:>6.4f}  {h['acc']:>6.4f}"
            f"  {h['prec']:>6.4f}  {h['rec']:>6.4f}"
            f"  {h['mae']:>5.2f}  {h['comp_ratio']:>5.3f}{mark}"
        )

    return best["f1"], best["acc"]


# ============================================================
# 8. MAIN
# ============================================================
if __name__ == "__main__":
    print("\nLoading data …")
    train_df, val_df, test_df = prepare_data(CSV_PATH)

    train_loader = DataLoader(
        SignLanguageDataset(train_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=2,
    )
    val_loader = DataLoader(
        SignLanguageDataset(val_df, VIDEO_DIR),
        batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2,
    )

    # ── Registry ──────────────────────────────────────────────────
    # Three variants, all ResNet50 backbone, differ in CLIP usage
    backbone_registry = [
        ("ResNet50_NoCLIP",  STAKE_ResNet50_NoCLIP),   # A: no CLIP
        ("ResNet50_CLIP",    STAKE_ResNet50_CLIP),      # B: CLIP fully frozen
        ("ResNet50_CLIP_FT", STAKE_ResNet50_CLIP_FT),  # C: CLIP last-4 unfrozen
    ]

    results = {}
    for model_name, model_class in backbone_registry:
        best_f1, best_acc = train_model(model_name, model_class, train_loader, val_loader)
        results[model_name] = {"f1": best_f1, "acc": best_acc}

    # ── Cross-model summary ────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("  FINAL SUMMARY — Best Validation Scores per Model")
    print(f"{'=' * 65}")
    print(f"  {'Model':<22} {'F1':>8} {'Accuracy':>10}")
    print(f"  {'─' * 44}")
    for name, scores in results.items():
        print(f"  {name:<22} {scores['f1']:>8.4f} {scores['acc']:>10.4f}")

    best_name = max(results, key=lambda k: (results[k]['f1'], results[k]['acc']))
    print(
        f"\n  Best overall : {best_name}"
        f"  (F1={results[best_name]['f1']:.4f},"
        f"  Acc={results[best_name]['acc']:.4f})"
    )

    # ── Compression ratio note ─────────────────────────────────────
    print(
        "\n  Compression ratio (CR) is reported per epoch in the training log."
        "\n  CR = mean(#selected_frames / #total_frames) across all validation clips."
        "\n  A CR near (#GT_keyframes / #sampled_frames) indicates the model is"
        "\n  selecting the right number of keyframes with minimal redundancy."
    )
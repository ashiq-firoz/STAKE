import os
import ast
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
from sklearn.metrics import average_precision_score, f1_score
from skimage.metrics import structural_similarity as ssim
from tqdm.auto import tqdm
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV_PATH = "Manually_Extracted_keyframes.csv"
VIDEO_DIR = "Videos_Cropped/train"

BATCH_SIZE = 1
EPOCHS = 10
LR = 1e-4
SAMPLE_INTERVAL_SEC = 0.5   # Sample one frame every 0.5 seconds
MAX_FRAMES_CAP = 64          # Safety cap so VRAM doesn't explode on long videos
MAX_FRAMES = MAX_FRAMES_CAP  # Backward compatibility alias
LABEL_TOLERANCE = 2         # A sampled frame is a GT keyframe if within ±2 original frames

# Evaluation quality thresholds (aligned with paper: SSIM + cosine + MAE)
SSIM_THRESHOLD   = 0.6       # Min SSIM between predicted and GT frame to count as visually correct
OF_WEIGHT        = 2.0       # How much more to weight high-motion frames in BCE loss

# ==========================================
# 2. DATA PREPARATION (Unchanged)
# ==========================================
def parse_keyframes(row):
    frames = set()
    for col in ['Keyframes_1', 'Keyframes_2', 'Keyframes_3']:
        if col in row and pd.notna(row[col]):
            val = str(row[col])
            if '-' in val:
                try:
                    start, end = map(int, val.split('-'))
                    frames.update(range(start, end + 1))
                except ValueError:
                    continue
    return list(frames)

# def prepare_data(csv_path):
#     print("Loading and filtering dataset...")
#     df = pd.read_csv(csv_path)
#     target_words = ['Aana', 'Acchan']
#     df_filtered = df[df['Video'].str.contains('|'.join(target_words), case=False, na=False)].copy()
#     df_filtered = df_filtered.reset_index(drop=True)
#     df_filtered['parsed_keyframes'] = df_filtered.apply(parse_keyframes, axis=1)

#     train_df, temp_df = train_test_split(df_filtered, test_size=0.3, random_state=42)
#     val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
#     return train_df, val_df, test_df

def prepare_data(csv_path):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    
    #FIX: Remove any rows where the 'Video' column is empty
    df = df.dropna(subset=['Video']) 
    
    # Ensure the 'Video' column only contains strings to prevent 'nan' conversion
    df = df[df['Video'].astype(str).str.lower() != 'nan']
    
    # We remove the target_words list and the filtering step 
    # to ensure all rows are included.
    df_filtered = df.copy() 
    
    df_filtered = df_filtered.reset_index(drop=True)
    df_filtered['parsed_keyframes'] = df_filtered.apply(parse_keyframes, axis=1)

    # Splitting the entire dataset
    train_df, temp_df = train_test_split(df_filtered, test_size=0.3, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    
    return train_df, val_df, test_df

# ==========================================
# 3. DATASET (FPS-based sampling + Tolerance Labels)
# ==========================================
class SignLanguageVideoDataset(Dataset):
    def __init__(self, dataframe, video_dir,
                 sample_interval_sec=SAMPLE_INTERVAL_SEC,
                 max_frames_cap=MAX_FRAMES_CAP,
                 label_tolerance=LABEL_TOLERANCE):
        self.df = dataframe.reset_index(drop=True)
        self.video_dir = video_dir
        self.sample_interval_sec = sample_interval_sec
        self.max_frames_cap = max_frames_cap
        self.label_tolerance = label_tolerance

        # Normalization for pre-trained CNNs/ViTs
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_name = str(row['Video']).strip()

        folder_name = video_name.split('_')[0]
        video_path = os.path.join(self.video_dir, folder_name, f"{video_name}.mp4")

        if not os.path.exists(video_path):
            video_path = video_path.replace('.mp4', '.MP4')
        if not os.path.exists(video_path):
            print(f"⚠️ Warning: Video file not found at {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total_frames <= 0 or fps <= 0:
            cap.release()
            return None

        # Sample one frame every `sample_interval_sec` seconds
        interval_frames = max(1, int(round(fps * self.sample_interval_sec)))
        indices = list(range(0, total_frames, interval_frames))

        if len(indices) > self.max_frames_cap:
            step = len(indices) // self.max_frames_cap
            indices = indices[::step][:self.max_frames_cap]

        frames_rgb = []          # for model input
        frames_gray = []         # for optical flow computation
        for f_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (224, 224))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (224, 224))
            else:
                rgb  = np.zeros((224, 224, 3), dtype=np.uint8)
                gray = np.zeros((224, 224),    dtype=np.uint8)
            frames_rgb.append(rgb)
            frames_gray.append(gray)
        cap.release()

        if len(frames_rgb) == 0:
            return None

        n = len(frames_rgb)

        # --- Optical Flow magnitude per frame (paper uses OF for normalization) ---
        # For each frame i, compute dense OF between frame i-1 and frame i.
        # High OF magnitude → fast motion → likely a transition keyframe.
        of_mag = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            flow = cv2.calcOpticalFlowFarneback(
                frames_gray[i - 1], frames_gray[i],
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean()
            of_mag[i] = float(mag)

        # Normalise to [0, 1] so it can be used as a loss weight
        of_max = of_mag.max()
        if of_max > 0:
            of_mag = of_mag / of_max
        flow_tensor = torch.from_numpy(of_mag)  # shape (T,)

        video_tensor = torch.from_numpy(np.array(frames_rgb)).permute(0, 3, 1, 2).float() / 255.0
        video_tensor = self.normalize(video_tensor)

        # --- Tolerance-based labeling ---
        pk = row['parsed_keyframes']
        target_keyframes = sorted(ast.literal_eval(pk) if isinstance(pk, str) else pk)

        labels = torch.zeros(n)
        for i, f_idx in enumerate(indices):
            for gt_f in target_keyframes:
                if abs(int(f_idx) - int(gt_f)) <= self.label_tolerance:
                    labels[i] = 1.0
                    break

        # Store raw frames (uint8, unnormalised) for SSIM eval — only keep keyframe candidates
        raw_frames = np.array(frames_gray, dtype=np.uint8)  # (T, H, W)

        return {
            'video':      video_tensor,
            'label':      labels,
            'flow':       flow_tensor,
            'indices':    indices,
            'raw_frames': raw_frames,   # numpy, not stacked into batch tensor
        }


def collate_fn(batch):
    """Pads variable-length sequences to the longest in the batch."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    max_t = max(item['video'].shape[0] for item in batch)
    padded_videos, padded_labels, padded_flows, masks = [], [], [], []
    raw_frames_list = []   # kept as a list-of-arrays (cannot be batched by torch easily)

    for item in batch:
        t = item['video'].shape[0]
        pad = max_t - t
        vid  = F.pad(item['video'], (0, 0, 0, 0, 0, 0, 0, pad))  # (T,C,H,W)
        lbl  = F.pad(item['label'],  (0, pad))
        flow = F.pad(item['flow'],   (0, pad))
        msk  = torch.cat([torch.ones(t), torch.zeros(pad)])
        padded_videos.append(vid)
        padded_labels.append(lbl)
        padded_flows.append(flow)
        masks.append(msk)
        raw_frames_list.append(item['raw_frames'])  # numpy (T_orig, H, W)

    return (
        torch.stack(padded_videos),
        torch.stack(padded_labels),
        torch.stack(padded_flows),
        torch.stack(masks),
        raw_frames_list,          # list of numpy arrays — one per sample in batch
    )

# ==========================================
# 4. MODEL (Added Temporal Differencing)
# ==========================================
class AdaptiveActivation(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

# class STAKE_Extractor(nn.Module):
#     def __init__(self, hidden_dim=512, num_layers=2):
#         super(STAKE_Extractor, self).__init__()

#         # A. DenseNet121 Backbone
#         densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
#         self.visual_backbone = densenet.features
#         self.global_pool = nn.AdaptiveAvgPool2d(1)

#         # B. CLIP ViT-B/32
#         self.clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
#         for param in self.clip_model.parameters():
#             param.requires_grad = False

#         # C. Feature Fusion Layer (1024 from DenseNet + 768 from CLIP)
#         self.fusion_layer = nn.Sequential(
#             nn.Linear(1024 + 768, 512),
#             AdaptiveActivation(),
#             nn.Dropout(0.3)
#         )

#         self.motion_fusion = nn.Linear(512 * 2, 512)
#         self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_dim, num_layers=num_layers,
#                             batch_first=True, bidirectional=True)

#         self.scoring_head = nn.Sequential(
#             nn.Linear(hidden_dim * 2, 256),
#             AdaptiveActivation(),
#             nn.Linear(256, 1)
#         )

#     def forward(self, x):
#         b, t, c, h, w = x.shape
#         x_flat = x.view(b * t, c, h, w)

#         with torch.no_grad():
#             # DenseNet feature extraction
#             cnn_features = self.visual_backbone(x_flat)
#             cnn_features = F.relu(cnn_features, inplace=True)
#             cnn_features = self.global_pool(cnn_features).view(b * t, -1)
            
#             clip_outputs = self.clip_model(pixel_values=x_flat)
#             semantic_features = clip_outputs.pooler_output

#         combined = torch.cat((cnn_features, semantic_features), dim=1)
#         static_fused = self.fusion_layer(combined).view(b, t, -1)

#         motion_features = torch.zeros_like(static_fused)
#         motion_features[:, 1:, :] = static_fused[:, 1:, :] - static_fused[:, :-1, :]

#         combined_temporal = torch.cat([static_fused, motion_features], dim=-1)
#         lstm_input = self.motion_fusion(combined_temporal)

#         lstm_out, _ = self.lstm(lstm_input)
#         scores = self.scoring_head(lstm_out)
#         return scores.squeeze(-1)

#class STAKE_Extractor(nn.Module):
#    def __init__(self, hidden_dim=512, num_layers=2):
#        super(STAKE_Extractor, self).__init__()
#
#        # A. MobileNetV2 Backbone
#        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
#        self.visual_backbone = mobilenet.features # Use .features for MobileNet
#        self.global_pool = nn.AdaptiveAvgPool2d(1)
#
#        # B. CLIP ViT-B/32
#        self.clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
#        for param in self.clip_model.parameters():
#            param.requires_grad = False
#
#        # C. Feature Fusion Layer (1280 from MobileNet + 768 from CLIP)
#        self.fusion_layer = nn.Sequential(
#            nn.Linear(1280 + 768, 512),
#            AdaptiveActivation(),
#            nn.Dropout(0.3)
#        )
#
#        self.motion_fusion = nn.Linear(512 * 2, 512)
#        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_dim, num_layers=num_layers,
#                            batch_first=True, bidirectional=True)
#
#        self.scoring_head = nn.Sequential(
#            nn.Linear(hidden_dim * 2, 256),
#            AdaptiveActivation(),
#            nn.Linear(256, 1)
#        )
#
#    def forward(self, x):
#        b, t, c, h, w = x.shape
#        x_flat = x.view(b * t, c, h, w)
#
#        with torch.no_grad():
#            # MobileNet feature extraction
#            cnn_features = self.visual_backbone(x_flat)
#            cnn_features = self.global_pool(cnn_features).view(b * t, -1)
#            
#            clip_outputs = self.clip_model(pixel_values=x_flat)
#            semantic_features = clip_outputs.pooler_output
#
#        combined = torch.cat((cnn_features, semantic_features), dim=1)
#        static_fused = self.fusion_layer(combined).view(b, t, -1)
#
#        motion_features = torch.zeros_like(static_fused)
#        motion_features[:, 1:, :] = static_fused[:, 1:, :] - static_fused[:, :-1, :]
#
#        combined_temporal = torch.cat([static_fused, motion_features], dim=-1)
#        lstm_input = self.motion_fusion(combined_temporal)
#
#        lstm_out, _ = self.lstm(lstm_input)
#        scores = self.scoring_head(lstm_out)
#        return scores.squeeze(-1)

class STAKE_Extractor(nn.Module):
   def __init__(self, hidden_dim=512, num_layers=2):
       super(STAKE_Extractor, self).__init__()

       resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
       #resnet = models.resnet152(weights=models.ResNet152_Weights.DEFAULT)
       self.visual_backbone = nn.Sequential(*list(resnet.children())[:-1])

       self.clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
       for param in self.clip_model.parameters():
           param.requires_grad = False

       self.fusion_layer = nn.Sequential(
           nn.Linear(2048 + 768, 512),
           AdaptiveActivation(),
           nn.Dropout(0.3)
       )

       # IMPROVEMENT: Layer to merge static features with motion/difference features
       self.motion_fusion = nn.Linear(512 * 2, 512)

       self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=True)

       self.scoring_head = nn.Sequential(
           nn.Linear(hidden_dim * 2, 256),
           AdaptiveActivation(),
           nn.Linear(256, 1)
       )

   def forward(self, x):
       b, t, c, h, w = x.shape
       x_flat = x.view(b * t, c, h, w)

       with torch.no_grad():
           cnn_features = self.visual_backbone(x_flat).view(b * t, -1)
           clip_outputs = self.clip_model(pixel_values=x_flat)
           semantic_features = clip_outputs.pooler_output

       combined = torch.cat((cnn_features, semantic_features), dim=1)
       static_fused = self.fusion_layer(combined).view(b, t, -1)

       # IMPROVEMENT: Compute Temporal Difference to capture "change in action"
       motion_features = torch.zeros_like(static_fused)
       motion_features[:, 1:, :] = static_fused[:, 1:, :] - static_fused[:, :-1, :]

       # Combine static appearance and dynamic motion
       combined_temporal = torch.cat([static_fused, motion_features], dim=-1)
       lstm_input = self.motion_fusion(combined_temporal)

       lstm_out, _ = self.lstm(lstm_input)
       scores = self.scoring_head(lstm_out)

       return scores.squeeze(-1)

# ==========================================
# 5. DIVERSE EXTRACTION (The final fix)
# ==========================================
def extract_diverse_keyframes(model, video_tensor, top_k=5, min_distance=2):
    """
    Extracts keyframes while forcing a minimum temporal distance (NMS)
    to prevent picking adjacent/identical frames.
    """
    model.eval()
    with torch.no_grad():
        video_tensor = video_tensor.unsqueeze(0).to(DEVICE) # Add batch dim
        logits = model(video_tensor).squeeze(0) # shape: (max_frames,)
        probs = torch.sigmoid(logits).cpu().numpy()

    selected_indices = []
    # Sort frame indices by model confidence (highest to lowest)
    sorted_idx = np.argsort(probs)[::-1]

    for idx in sorted_idx:
        # Check if this frame is far enough from already selected frames
        if all(abs(idx - selected) >= min_distance for selected in selected_indices):
            selected_indices.append(idx)
        if len(selected_indices) >= top_k:
            break

    # Return chronologically sorted keyframe indices
    return sorted(selected_indices), probs


# ==========================================
# 5. TRAINING & EVALUATION LOGIC
# ==========================================
def _compute_ssim_score(pred_frame_gray, gt_frame_gray):
    """
    Compute Structural Similarity (SSIM) between two grayscale frames.
    Both should be uint8 numpy arrays of the same shape.
    SSIM ∈ [-1, 1]; 1 = identical. Paper uses SSIM as a primary
    keyframe quality criterion alongside cosine similarity.
    """
    score, _ = ssim(pred_frame_gray, gt_frame_gray, full=True, data_range=255)
    return float(score)


def _match_and_score(pred_positions, gt_positions,
                     raw_frames, tolerance=LABEL_TOLERANCE):
    """
    Greedy nearest-neighbour matching with SSIM visual quality scoring.

    For every predicted position that is within `tolerance` sampled-frame
    positions of a GT position, we:
      1. Count it as a TP (temporal match)
      2. Compute SSIM between the predicted frame and the GT frame
         to measure visual / pose quality of the match

    Returns:
        tp          : int   — number of temporally matched predictions
        ssim_scores : list  — SSIM value for each TP match
    """
    matched_gt = set()
    tp = 0
    ssim_scores = []

    for p in sorted(pred_positions):
        best_dist, best_g = float('inf'), None
        for g in gt_positions:
            d = abs(p - g)
            if d <= tolerance and d < best_dist and g not in matched_gt:
                best_dist, best_g = d, g
        if best_g is not None:
            tp += 1
            matched_gt.add(best_g)
            # Visual quality: SSIM between predicted frame and matched GT frame
            if raw_frames is not None and p < len(raw_frames) and best_g < len(raw_frames):
                s = _compute_ssim_score(raw_frames[p], raw_frames[best_g])
                ssim_scores.append(s)

    return tp, ssim_scores


def train_one_epoch(model, loader, optimizer, criterion, device, epoch_idx):
    model.train()
    running_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch_idx+1} [Train]", unit="batch", leave=False)

    for batch in pbar:
        if batch is None:
            continue

        videos, labels, flows, masks, _ = batch   # _ = raw_frames (not used in training)
        videos = videos.to(device)
        labels = labels.to(device).float()
        flows  = flows.to(device).float()
        masks  = masks.to(device).float()

        optimizer.zero_grad()
        outputs = model(videos)  # (B, T) logits

        # Per-frame BCE loss weighted by optical flow magnitude.
        # High-motion frames (where true keyframes live) get OF_WEIGHT× the gradient.
        # Low-motion / padding frames → weight ≈ 1× (or 0 via mask).
        of_weight = 1.0 + (OF_WEIGHT - 1.0) * flows   # scale: [1, OF_WEIGHT]
        per_frame_loss = criterion(outputs, labels)     # (B, T), reduction='none'
        weighted_loss  = per_frame_loss * of_weight * masks
        loss = weighted_loss.sum() / masks.sum().clamp(min=1)

        loss.backward()
        optimizer.step()

        batch_size = videos.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(total_samples, 1)


def evaluate(model, loader, criterion, device, desc="Val", eval_tolerance=LABEL_TOLERANCE):
    """
    Evaluation with three complementary metrics aligned with the paper:

    1. mAP  — mean Average Precision over the full P-R curve (primary metric).
               mAP does not require a fixed threshold; it rewards the model for
               ranking keyframes above non-keyframes, which is the paper's framing.

    2. SSIM Quality Score — for each temporally-matched pred/GT pair, compute SSIM
               between the actual predicted and GT frames. Measures visual/pose
               similarity, not just position closeness.

    3. F1 @ 0.5 threshold — kept for backward comparability with previous runs.
    """
    model.eval()
    running_loss  = 0.0
    total_samples = 0

    all_ap, all_ssim, all_f1 = [], [], []

    pbar = tqdm(loader, desc=f"Evaluating [{desc}]", unit="batch", leave=False)

    with torch.no_grad():
        for batch in pbar:
            if batch is None:
                continue

            videos, labels, flows, masks, raw_frames_list = batch
            videos = videos.to(device)
            labels = labels.to(device).float()
            flows  = flows.to(device).float()
            masks  = masks.to(device).float()

            outputs = model(videos)   # (B, T) logits

            of_weight    = 1.0 + (OF_WEIGHT - 1.0) * flows
            per_frame_loss = criterion(outputs, labels)
            weighted_loss  = per_frame_loss * of_weight * masks
            loss = weighted_loss.sum() / masks.sum().clamp(min=1)
            running_loss  += loss.item() * videos.size(0)
            total_samples += videos.size(0)

            probs = torch.sigmoid(outputs).cpu()   # (B, T)

            for b in range(videos.size(0)):
                valid_len  = int(masks[b].sum().item())
                probs_b    = probs[b, :valid_len].numpy()
                labels_b   = labels[b, :valid_len].cpu().numpy()
                raw_frames = raw_frames_list[b]          # (T_orig, H, W) uint8

                # ── 1. mAP ───────────────────────────────────────────────────
                # average_precision_score implements the area-under-PR-curve.
                # It handles missing positives gracefully.
                if labels_b.sum() > 0:
                    ap = average_precision_score(labels_b, probs_b)
                    all_ap.append(ap)

                # ── 2. SSIM visual quality (at 0.5 threshold) ────────────────
                pred_positions = [i for i in range(valid_len) if probs_b[i] > 0.5]
                gt_positions   = [i for i in range(valid_len) if labels_b[i] == 1.0]

                tp, ssim_scores = _match_and_score(
                    pred_positions, gt_positions, raw_frames, eval_tolerance
                )
                if ssim_scores:
                    all_ssim.append(np.mean(ssim_scores))

                # ── 3. F1 @ 0.5 ──────────────────────────────────────────────
                pred_bin = (probs_b > 0.5).astype(float)
                if labels_b.sum() > 0 or pred_bin.sum() > 0:
                    f1 = f1_score(labels_b, pred_bin, zero_division=0)
                    all_f1.append(f1)

    epoch_loss  = running_loss / max(total_samples, 1)
    mean_map    = float(np.mean(all_ap))   if all_ap   else 0.0
    mean_ssim   = float(np.mean(all_ssim)) if all_ssim else 0.0
    mean_f1     = float(np.mean(all_f1))   if all_f1   else 0.0
    return epoch_loss, mean_map, mean_ssim, mean_f1

# ==========================================
# 6. MAIN EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    # 1. Prepare Data
    train_df, val_df, test_df = prepare_data(CSV_PATH)

    # 2. Init Datasets and Loaders
    print("\nInitializing Datasets and Dataloaders...")
    print(f"   Sampling strategy : 1 frame every {SAMPLE_INTERVAL_SEC}s (capped at {MAX_FRAMES_CAP})")
    print(f"   Label tolerance   : ±{LABEL_TOLERANCE} original frames")

    train_dataset = SignLanguageVideoDataset(train_df, VIDEO_DIR)
    val_dataset   = SignLanguageVideoDataset(val_df,   VIDEO_DIR)
    test_dataset  = SignLanguageVideoDataset(test_df,  VIDEO_DIR)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

    # 3. Init Model, Loss, Optimizer
    model = STAKE_Extractor().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(reduction='none')  # 'none' needed for per-frame mask
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 4. Training Loop
    print("\nStarting Optimized Training...")
    for epoch in range(EPOCHS):
        torch.cuda.empty_cache()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch)
        val_loss, val_map, val_ssim, val_f1 = evaluate(model, val_loader, criterion, DEVICE, desc="Val")

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val mAP: {val_map:.4f} | "
            f"Val SSIM: {val_ssim:.4f} | "
            f"Val F1@0.5: {val_f1:.4f}"
        )

    # 5. Final Testing
    print("\n" + "="*50)
    print("Running Final Evaluation on Test Dataset...")
    print("="*50)

    test_loss, test_map, test_ssim, test_f1 = evaluate(model, test_loader, criterion, DEVICE, desc="Test")

    print(f"Overall Test Set Results:")
    print(f"Loss:           {test_loss:.4f}")
    print(f"mAP (primary):  {test_map:.4f}   ← main metric (area under P-R curve)")
    print(f"SSIM Quality:   {test_ssim:.4f}  ← visual/pose match score (0-1, higher=better)")
    print(f"F1 @ 0.5:       {test_f1:.4f}   ← binary threshold metric for comparability")

    # ==========================================
    # 7. SAVE MODEL LOCALLY
    # ==========================================
    MODEL_SAVE_PATH = "keyframe-extractor-v5.pth"

    checkpoint = {
        'epoch': EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': train_loss,
        'config': {
            'hidden_dim': 512,
            'num_layers': 2,
            'sample_interval_sec': SAMPLE_INTERVAL_SEC,
            'max_frames_cap':      MAX_FRAMES_CAP,
            'label_tolerance':     LABEL_TOLERANCE,
            'of_weight':           OF_WEIGHT,
            'lr':                  LR,
        }
    }

    torch.save(checkpoint, MODEL_SAVE_PATH)
    print(f"\n✅ Model successfully saved to: {MODEL_SAVE_PATH}")

    # # If you are using Google Colab and want to download it immediately to your PC:
    # from google.colab import files
    # files.download(MODEL_SAVE_PATH)

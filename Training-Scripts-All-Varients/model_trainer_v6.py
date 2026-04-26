"""
STAKE Keyframe Extractor — v6
================================
Key changes vs v5:
  1. MediaPipe Tasks API (≥0.10.x) replaces legacy mp.solutions.pose
  2. Pose-Keypoint Distance (NPKD) replaces SSIM for visual quality scoring
  3. Count-Regularisation Loss: MSE(Σσ(logits), Σlabels) → fixes F1 degradation
     from count mismatch (the primary cause of low F1 in v5)
  4. Adaptive Top-K extraction: at inference, top_k is set to the predicted
     positive count (Σσ(logits) > calibration_threshold), not a fixed integer
  5. Soft-NMS applied after Top-K to remove temporally redundant picks

Author: Research CV Team
"""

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
from tqdm.auto import tqdm
import warnings

# ── MediaPipe Tasks (new API ≥0.10.x) ──────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.framework.formats import landmark_pb2

warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV_PATH    = "Manually_Extracted_keyframes.csv"
VIDEO_DIR   = "Videos_Cropped/train"

# MediaPipe model asset — download once:
# wget -q https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
MP_MODEL_PATH = "pose_landmarker_lite.task"

BATCH_SIZE          = 1
EPOCHS              = 10
LR                  = 1e-4
SAMPLE_INTERVAL_SEC = 0.5
MAX_FRAMES_CAP      = 64
LABEL_TOLERANCE     = 2

# Loss weights
OF_WEIGHT           = 2.0   # optical-flow motion weighting in BCE
COUNT_REG_WEIGHT    = 0.3   # weight of count-regularisation MSE term

# Pose quality threshold (NPKD ≤ threshold → match is visually correct)
# NPKD is normalised by torso diagonal; 0.15 ≈ 15% of body height
NPKD_THRESHOLD      = 0.15

# Inference: min temporal distance between selected keyframes (frames)
MIN_KF_DISTANCE     = 2

# ==========================================
# 2. MEDIAPIPE POSE HELPER (new Tasks API)
# ==========================================

def _build_pose_landmarker(model_path: str) -> PoseLandmarker:
    """
    Build a MediaPipe PoseLandmarker using the new Tasks API.
    RunningMode.IMAGE → stateless, one frame at a time (safe for batch eval).
    """
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return PoseLandmarker.create_from_options(options)


def _extract_pose_landmarks(landmarker: PoseLandmarker,
                             frame_rgb: np.ndarray) -> np.ndarray | None:
    """
    Run pose detection on a single RGB frame (uint8, HxWx3).
    Returns (33, 3) array of (x, y, z) normalised coords, or None if no pose.

    New API: wrap numpy array in mp.Image with format ImageFormat.SRGB.
    """
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=frame_rgb.astype(np.uint8)
    )
    result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None
    lm = result.pose_landmarks[0]  # first (and only) person
    return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)  # (33, 3)


def _torso_size(landmarks: np.ndarray) -> float:
    """
    Normalisation factor: diagonal of the torso bounding box.
    Uses shoulder midpoint → hip midpoint, which is body-scale invariant.
    Landmark indices (MediaPipe Pose 33-point):
        11 = left shoulder, 12 = right shoulder
        23 = left hip,      24 = right hip
    """
    l_sh, r_sh = landmarks[11, :2], landmarks[12, :2]
    l_hp, r_hp = landmarks[23, :2], landmarks[24, :2]
    shoulder_mid = (l_sh + r_sh) / 2.0
    hip_mid      = (l_hp + r_hp) / 2.0
    size = np.linalg.norm(shoulder_mid - hip_mid)
    return max(size, 1e-6)


def compute_npkd(lm_pred: np.ndarray | None,
                 lm_gt:   np.ndarray | None) -> float | None:
    """
    Normalised Pose Keypoint Distance (NPKD).

    NPKD = mean_over_joints( ||pred_j - gt_j|| ) / torso_size(gt)

    Lower is better.  Returns None if either frame has no detected pose
    (we simply skip those pairs in the metric accumulator).

    Rationale: SSIM measures pixel similarity, which fails for sign language
    because the same hand sign can appear at slightly different spatial positions
    or against different backgrounds, yielding low SSIM despite semantic
    equivalence.  NPKD operates on the skeleton geometry instead.
    """
    if lm_pred is None or lm_gt is None:
        return None
    dists = np.linalg.norm(lm_pred[:, :2] - lm_gt[:, :2], axis=1)  # (33,)
    torso = _torso_size(lm_gt)
    return float(dists.mean() / torso)


# ==========================================
# 3. DATA PREPARATION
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


def prepare_data(csv_path):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['Video'])
    df = df[df['Video'].astype(str).str.lower() != 'nan']
    df_filtered = df.copy()
    df_filtered = df_filtered.reset_index(drop=True)
    df_filtered['parsed_keyframes'] = df_filtered.apply(parse_keyframes, axis=1)

    train_df, temp_df = train_test_split(df_filtered, test_size=0.3, random_state=42)
    val_df,   test_df = train_test_split(temp_df,     test_size=0.5, random_state=42)
    return train_df, val_df, test_df


# ==========================================
# 4. DATASET
# ==========================================
class SignLanguageVideoDataset(Dataset):
    def __init__(self, dataframe, video_dir,
                 sample_interval_sec=SAMPLE_INTERVAL_SEC,
                 max_frames_cap=MAX_FRAMES_CAP,
                 label_tolerance=LABEL_TOLERANCE):
        self.df               = dataframe.reset_index(drop=True)
        self.video_dir        = video_dir
        self.sample_interval_sec = sample_interval_sec
        self.max_frames_cap   = max_frames_cap
        self.label_tolerance  = label_tolerance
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
            video_path = video_path.replace('.mp4', '.MP4')
        if not os.path.exists(video_path):
            print(f"⚠️  Video not found: {video_path}")
            return None

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS)
        if total_frames <= 0 or fps <= 0:
            cap.release()
            return None

        interval_frames = max(1, int(round(fps * self.sample_interval_sec)))
        indices = list(range(0, total_frames, interval_frames))
        if len(indices) > self.max_frames_cap:
            step    = len(indices) // self.max_frames_cap
            indices = indices[::step][:self.max_frames_cap]

        frames_rgb  = []
        frames_gray = []
        for f_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if ret:
                rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb  = cv2.resize(rgb,  (224, 224))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (224, 224))
            else:
                rgb  = np.zeros((224, 224, 3), dtype=np.uint8)
                gray = np.zeros((224, 224),    dtype=np.uint8)
            frames_rgb.append(rgb)
            frames_gray.append(gray)
        cap.release()

        if not frames_rgb:
            return None

        n = len(frames_rgb)

        # ── Optical flow magnitude (for loss weighting) ──────────────────────
        of_mag = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            flow = cv2.calcOpticalFlowFarneback(
                frames_gray[i - 1], frames_gray[i],
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            of_mag[i] = float(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2).mean())
        of_max = of_mag.max()
        if of_max > 0:
            of_mag /= of_max
        flow_tensor = torch.from_numpy(of_mag)

        # ── Normalised video tensor ──────────────────────────────────────────
        video_tensor = (
            torch.from_numpy(np.array(frames_rgb))
            .permute(0, 3, 1, 2).float() / 255.0
        )
        video_tensor = self.normalize(video_tensor)

        # ── Tolerance labels ─────────────────────────────────────────────────
        pk = row['parsed_keyframes']
        target_keyframes = sorted(
            ast.literal_eval(pk) if isinstance(pk, str) else pk
        )
        labels = torch.zeros(n)
        for i, f_idx in enumerate(indices):
            for gt_f in target_keyframes:
                if abs(int(f_idx) - int(gt_f)) <= self.label_tolerance:
                    labels[i] = 1.0
                    break

        # raw RGB frames stored for pose extraction during evaluation
        raw_frames_rgb = np.array(frames_rgb, dtype=np.uint8)   # (T, 224, 224, 3)

        return {
            'video':          video_tensor,
            'label':          labels,
            'flow':           flow_tensor,
            'indices':        indices,
            'raw_frames_rgb': raw_frames_rgb,
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    max_t = max(item['video'].shape[0] for item in batch)
    padded_videos, padded_labels, padded_flows, masks = [], [], [], []
    raw_rgb_list = []

    for item in batch:
        t   = item['video'].shape[0]
        pad = max_t - t
        padded_videos.append(F.pad(item['video'], (0,0,0,0,0,0,0,pad)))
        padded_labels.append(F.pad(item['label'], (0, pad)))
        padded_flows.append( F.pad(item['flow'],  (0, pad)))
        masks.append(torch.cat([torch.ones(t), torch.zeros(pad)]))
        raw_rgb_list.append(item['raw_frames_rgb'])

    return (
        torch.stack(padded_videos),
        torch.stack(padded_labels),
        torch.stack(padded_flows),
        torch.stack(masks),
        raw_rgb_list,
    )


# ==========================================
# 5. MODEL
# ==========================================
class AdaptiveActivation(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class STAKE_Extractor(nn.Module):
    def __init__(self, hidden_dim=512, num_layers=2):
        super().__init__()

        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.visual_backbone = nn.Sequential(*list(resnet.children())[:-1])

        self.clip_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.fusion_layer = nn.Sequential(
            nn.Linear(2048 + 768, 512),
            AdaptiveActivation(),
            nn.Dropout(0.3)
        )
        self.motion_fusion  = nn.Linear(512 * 2, 512)
        self.lstm = nn.LSTM(512, hidden_dim, num_layers,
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
            cnn_feat = self.visual_backbone(x_flat).view(b * t, -1)
            clip_out = self.clip_model(pixel_values=x_flat)
            sem_feat = clip_out.pooler_output

        fused       = self.fusion_layer(torch.cat([cnn_feat, sem_feat], dim=1))
        static      = fused.view(b, t, -1)

        motion      = torch.zeros_like(static)
        motion[:, 1:] = static[:, 1:] - static[:, :-1]

        lstm_in, _  = self.lstm(self.motion_fusion(torch.cat([static, motion], dim=-1)))
        return self.scoring_head(lstm_in).squeeze(-1)   # (B, T)


# ==========================================
# 6. INFERENCE: ADAPTIVE TOP-K + SOFT-NMS
# ==========================================
def extract_diverse_keyframes(model, video_tensor,
                               calibration_threshold=0.5,
                               min_distance=MIN_KF_DISTANCE):
    """
    Adaptive Top-K extraction:
      1. Predict P = Σ(σ(logits) > calibration_threshold) as the estimated
         keyframe count for this video.  This is directly calibrated against
         the training signal and avoids the 'fixed top-5' mismatch that
         hurt F1 in v5.
      2. Apply greedy Soft-NMS: iterate in descending score order and suppress
         frames within min_distance of an already-accepted frame.

    Justification for count adaptivity:
      If the model assigns 8 frames a probability > 0.5 but only 5 are GT,
      extracting all 8 inflates FP and tanks precision.  By anchoring top_k
      to the model's own probability mass we respect its uncertainty estimate.
    """
    model.eval()
    with torch.no_grad():
        logits = model(video_tensor.unsqueeze(0).to(DEVICE)).squeeze(0)
        probs  = torch.sigmoid(logits).cpu().numpy()

    # Adaptive count: number of frames the model is confident about
    top_k = max(1, int((probs > calibration_threshold).sum()))

    selected = []
    for idx in np.argsort(probs)[::-1]:
        if all(abs(idx - s) >= min_distance for s in selected):
            selected.append(int(idx))
        if len(selected) >= top_k:
            break

    return sorted(selected), probs


# ==========================================
# 7. COUNT-REGULARISATION LOSS
# ==========================================
def count_regularisation_loss(logits: torch.Tensor,
                               labels: torch.Tensor,
                               masks:  torch.Tensor) -> torch.Tensor:
    """
    MSE between:
      • predicted positive count  = Σ σ(logits)  over valid frames
      • GT positive count         = Σ labels      over valid frames

    This directly penalises the model when it predicts the wrong *number* of
    keyframes — the root cause of the F1 gap in v5 where recall was 0.5985
    but precision was 0.6832, indicating systematic over-prediction in some
    videos and under-prediction in others.

    Normalised per video by valid-frame count to make the loss scale-invariant
    (short videos ≠ long videos in raw count space).
    """
    losses = []
    B = logits.shape[0]
    for b in range(B):
        valid_len = int(masks[b].sum().item())
        if valid_len == 0:
            continue
        pred_count = torch.sigmoid(logits[b, :valid_len]).sum()
        gt_count   = labels[b, :valid_len].sum()
        # Normalise by video length → relative count error
        losses.append(((pred_count - gt_count) / valid_len) ** 2)
    if not losses:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(losses).mean()


# ==========================================
# 8. POSE METRIC: NPKD-BASED MATCH SCORING
# ==========================================
def _match_and_score_pose(pred_positions: list,
                           gt_positions:   list,
                           raw_frames_rgb: np.ndarray,
                           landmarker:     PoseLandmarker,
                           tolerance:      int = LABEL_TOLERANCE) -> tuple[int, list]:
    """
    Greedy nearest-neighbour matching on temporal positions, with NPKD as the
    visual quality metric for each TP match.

    NPKD replaces SSIM because:
      - SSIM is pixel-level: sign language videos can have identical signs at
        different spatial positions (signer moves slightly) → low SSIM, correct sign.
      - NPKD is pose-level: compares skeleton joint coordinates normalised by
        torso size → robust to position shifts and background changes.

    Returns:
        tp          : int   — temporally matched predictions
        npkd_scores : list  — NPKD per TP match (lower = better; None if no pose)
    """
    matched_gt = set()
    tp, npkd_scores = 0, []

    for p in sorted(pred_positions):
        best_dist, best_g = float('inf'), None
        for g in gt_positions:
            d = abs(p - g)
            if d <= tolerance and d < best_dist and g not in matched_gt:
                best_dist, best_g = d, g

        if best_g is not None:
            tp += 1
            matched_gt.add(best_g)

            # Pose quality: NPKD between predicted and GT frame
            if (raw_frames_rgb is not None
                    and p    < len(raw_frames_rgb)
                    and best_g < len(raw_frames_rgb)):
                lm_pred = _extract_pose_landmarks(landmarker, raw_frames_rgb[p])
                lm_gt   = _extract_pose_landmarks(landmarker, raw_frames_rgb[best_g])
                npkd    = compute_npkd(lm_pred, lm_gt)
                if npkd is not None:
                    npkd_scores.append(npkd)

    return tp, npkd_scores


# ==========================================
# 9. TRAINING
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, epoch_idx):
    model.train()
    running_loss  = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch_idx+1} [Train]", unit="batch", leave=False)
    for batch in pbar:
        if batch is None:
            continue
        videos, labels, flows, masks, _ = batch
        videos = videos.to(device)
        labels = labels.to(device).float()
        flows  = flows.to(device).float()
        masks  = masks.to(device).float()

        optimizer.zero_grad()
        logits = model(videos)   # (B, T)

        # ── 1. Optical-flow-weighted BCE ─────────────────────────────────────
        of_weight    = 1.0 + (OF_WEIGHT - 1.0) * flows
        per_frame    = criterion(logits, labels)          # (B, T), reduction='none'
        weighted_bce = (per_frame * of_weight * masks).sum() / masks.sum().clamp(1)

        # ── 2. Count regularisation ──────────────────────────────────────────
        cnt_loss = count_regularisation_loss(logits, labels, masks)

        loss = weighted_bce + COUNT_REG_WEIGHT * cnt_loss
        loss.backward()
        optimizer.step()

        bs            = videos.size(0)
        running_loss  += loss.item() * bs
        total_samples += bs
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         bce=f"{weighted_bce.item():.4f}",
                         cnt=f"{cnt_loss.item():.4f}")

    return running_loss / max(total_samples, 1)


# ==========================================
# 10. EVALUATION
# ==========================================
def evaluate(model, loader, criterion, device,
             landmarker: PoseLandmarker,
             desc="Val",
             eval_tolerance=LABEL_TOLERANCE):
    """
    Three metrics:
      1. mAP        — area under P-R curve (primary, threshold-free)
      2. NPKD       — pose distance for each TP match (replaces SSIM)
                      lower is better; ≤ NPKD_THRESHOLD counts as correct pose
      3. F1 @ adaptive threshold — uses the model's own probability mass to
                      set top_k instead of a fixed 0.5 cutoff
    """
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_ap, all_npkd, all_f1 = [], [], []

    pbar = tqdm(loader, desc=f"Evaluating [{desc}]", unit="batch", leave=False)
    with torch.no_grad():
        for batch in pbar:
            if batch is None:
                continue
            videos, labels, flows, masks, raw_rgb_list = batch
            videos = videos.to(device)
            labels = labels.to(device).float()
            flows  = flows.to(device).float()
            masks  = masks.to(device).float()

            logits = model(videos)

            of_weight  = 1.0 + (OF_WEIGHT - 1.0) * flows
            per_frame  = criterion(logits, labels)
            weighted   = (per_frame * of_weight * masks).sum() / masks.sum().clamp(1)
            cnt_loss   = count_regularisation_loss(logits, labels, masks)
            loss       = weighted + COUNT_REG_WEIGHT * cnt_loss

            running_loss  += loss.item() * videos.size(0)
            total_samples += videos.size(0)

            probs = torch.sigmoid(logits).cpu()

            for b in range(videos.size(0)):
                valid_len  = int(masks[b].sum().item())
                probs_b    = probs[b, :valid_len].numpy()
                labels_b   = labels[b, :valid_len].cpu().numpy()
                raw_rgb    = raw_rgb_list[b]                # (T, 224, 224, 3)

                # ── 1. mAP ───────────────────────────────────────────────────
                if labels_b.sum() > 0:
                    all_ap.append(average_precision_score(labels_b, probs_b))

                # ── 2. Adaptive threshold for F1 & pose eval ─────────────────
                #    top_k = count of frames model assigns prob > 0.5
                #    then pick those top-k frames sorted by prob (descending)
                #    and apply soft-NMS to avoid redundant adjacent picks
                top_k = max(1, int((probs_b > 0.5).sum()))
                selected = []
                for idx in np.argsort(probs_b)[::-1]:
                    if all(abs(idx - s) >= MIN_KF_DISTANCE for s in selected):
                        selected.append(int(idx))
                    if len(selected) >= top_k:
                        break
                pred_positions = sorted(selected)
                gt_positions   = [i for i in range(valid_len) if labels_b[i] == 1.0]

                # ── 3. NPKD pose scoring ──────────────────────────────────────
                tp, npkd_scores = _match_and_score_pose(
                    pred_positions, gt_positions, raw_rgb, landmarker, eval_tolerance
                )
                if npkd_scores:
                    all_npkd.append(float(np.mean(npkd_scores)))

                # ── 4. F1 using adaptive pred_positions ───────────────────────
                pred_bin   = np.zeros(valid_len)
                for p in pred_positions:
                    if p < valid_len:
                        pred_bin[p] = 1.0
                if labels_b.sum() > 0 or pred_bin.sum() > 0:
                    all_f1.append(f1_score(labels_b, pred_bin, zero_division=0))

    epoch_loss = running_loss / max(total_samples, 1)
    mean_map   = float(np.mean(all_ap))   if all_ap   else 0.0
    mean_npkd  = float(np.mean(all_npkd)) if all_npkd else 0.0
    mean_f1    = float(np.mean(all_f1))   if all_f1   else 0.0
    return epoch_loss, mean_map, mean_npkd, mean_f1


# ==========================================
# 11. MAIN
# ==========================================
if __name__ == "__main__":
    # ── Build MediaPipe landmarker (shared across train/val/test) ─────────────
    if not os.path.exists(MP_MODEL_PATH):
        raise FileNotFoundError(
            f"MediaPipe model not found at '{MP_MODEL_PATH}'.\n"
            "Download it with:\n"
            "  wget https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        )
    print(f"Loading MediaPipe PoseLandmarker from '{MP_MODEL_PATH}' …")
    landmarker = _build_pose_landmarker(MP_MODEL_PATH)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_df, val_df, test_df = prepare_data(CSV_PATH)

    print("\nInitialising datasets …")
    print(f"  Sampling   : 1 frame / {SAMPLE_INTERVAL_SEC}s  (cap {MAX_FRAMES_CAP})")
    print(f"  Tolerance  : ±{LABEL_TOLERANCE} original frames")
    print(f"  Count-reg λ: {COUNT_REG_WEIGHT}")

    train_ds = SignLanguageVideoDataset(train_df, VIDEO_DIR)
    val_ds   = SignLanguageVideoDataset(val_df,   VIDEO_DIR)
    test_ds  = SignLanguageVideoDataset(test_df,  VIDEO_DIR)

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = STAKE_Extractor().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\nStarting training …")
    best_val_f1  = 0.0
    best_ckpt    = "keyframe-extractor-v6-best.pth"

    for epoch in range(EPOCHS):
        torch.cuda.empty_cache()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE, epoch
        )
        val_loss, val_map, val_npkd, val_f1 = evaluate(
            model, val_loader, criterion, DEVICE, landmarker, desc="Val"
        )
        scheduler.step()

        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val mAP: {val_map:.4f} "
            f"| Val NPKD: {val_npkd:.4f} "    # lower is better
            f"| Val F1: {val_f1:.4f}"
        )

        # Save best checkpoint (by F1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_map': val_map,
            }, best_ckpt)
            print(f"  ✅ Best model saved (F1={val_f1:.4f})")

    # ── Final test ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Final Evaluation on Test Set")
    print("=" * 60)
    # Load best checkpoint
    ckpt = torch.load(best_ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])

    test_loss, test_map, test_npkd, test_f1 = evaluate(
        model, test_loader, criterion, DEVICE, landmarker, desc="Test"
    )
    print(f"Loss  : {test_loss:.4f}")
    print(f"mAP   : {test_map:.4f}  ← primary (area under P-R curve)")
    print(f"NPKD  : {test_npkd:.4f} ← mean pose keypoint distance (lower=better)")
    print(f"F1    : {test_f1:.4f}   ← adaptive-threshold binary metric")

    # ── Save final checkpoint ─────────────────────────────────────────────────
    FINAL_SAVE = "keyframe-extractor-v6.pth"
    torch.save({
        'epoch': EPOCHS,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss':   test_loss,
        'config': {
            'hidden_dim':           512,
            'num_layers':           2,
            'sample_interval_sec':  SAMPLE_INTERVAL_SEC,
            'max_frames_cap':       MAX_FRAMES_CAP,
            'label_tolerance':      LABEL_TOLERANCE,
            'of_weight':            OF_WEIGHT,
            'count_reg_weight':     COUNT_REG_WEIGHT,
            'lr':                   LR,
            'mediapipe_model':      MP_MODEL_PATH,
        }
    }, FINAL_SAVE)
    print(f"\n✅ Final model saved → {FINAL_SAVE}")

    landmarker.close()
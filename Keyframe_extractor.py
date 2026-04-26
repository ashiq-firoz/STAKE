import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
from torchvision import models, transforms
from transformers import CLIPVisionModel
from tqdm import tqdm

# ==========================================
# 1. MODEL DEFINITIONS (from train.py)
# ==========================================

class _STAKEBase(nn.Module):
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
        raise NotImplementedError

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_flat = x.view(b * t, c, h, w)

        with torch.no_grad():
            cnn  = self._extract_cnn(x_flat)
            clip = self.clip(pixel_values=x_flat).pooler_output

        fused = torch.cat([cnn, clip], dim=1)
        fused = self.drop(F.relu(self.fc(fused)))
        fused = fused.view(b, t, -1)

        out, _ = self.lstm(fused)
        out    = self.head(out)
        return out.squeeze(-1)

class STAKE_ResNet50(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=2048)
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

    def _extract_cnn(self, x_flat):
        return self.backbone(x_flat).view(x_flat.size(0), -1)

class STAKE_DenseNet121(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1024)
        densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        self.backbone = densenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)

class STAKE_MobileNetV2(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1280)
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)

class STAKE_EfficientNet(_STAKEBase):
    def __init__(self):
        super().__init__(cnn_dim=1280)
        efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        self.backbone = efficientnet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def _extract_cnn(self, x_flat):
        return self.pool(self.backbone(x_flat)).view(x_flat.size(0), -1)

# ==========================================
# 2. UTILS & PROCESSING (from Keyframe_storage_9_frames.py)
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

def load_video(path, target_fps=5):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {path}")
        return None, None, None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if total <= 0 or fps <= 0:
        print(f"[ERROR] Invalid video: {path}")
        cap.release()
        return None, None, None

    interval = max(1, int(fps / target_fps))
    indices = list(range(0, total, interval))

    frames_resized = []
    frames_original = []

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        frames_original.append(frame.copy())
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        frames_resized.append(frame_resized)

    cap.release()
    if len(frames_resized) == 0:
        return None, None, None

    vid = torch.from_numpy(np.array(frames_resized)).permute(0, 3, 1, 2).float() / 255.0
    vid = normalize(vid)
    return vid.unsqueeze(0).to(device), frames_original, indices

def extract_keyframes(model, video_path, output_root, top_k=9, target_fps=5):
    vid_tensor, raw_frames, indices = load_video(video_path, target_fps)
    if vid_tensor is None:
        return

    with torch.no_grad():
        out = model(vid_tensor)
        probs = torch.sigmoid(out).cpu().numpy()[0]

    k = min(top_k, len(probs))
    top_idx = np.argsort(probs)[-k:]

    # Build output path based on structure
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    parent_dir = os.path.basename(os.path.dirname(video_path))
    save_dir = os.path.join(output_root, parent_dir, video_name)
    os.makedirs(save_dir, exist_ok=True)

    saved_count = 0
    for rank, idx in enumerate(top_idx):
        if idx >= len(raw_frames):
            continue
        frame = raw_frames[idx]
        frame_id = int(indices[idx])
        save_path = os.path.join(save_dir, f"kf_{rank}_frame_{frame_id}.jpg")
        if cv2.imwrite(save_path, frame):
            saved_count += 1

    return saved_count

def main():
    parser = argparse.ArgumentParser(description="STAKE Keyframe Extractor")
    parser.add_argument("--model", type=str, default="DenseNet121", 
                        choices=["ResNet50", "DenseNet121", "MobileNetV2", "EfficientNet"],
                        help="Model backbone to use")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument("--input", type=str, required=True, help="Input video file or directory")
    parser.add_argument("--output", type=str, default="Outputs/Extracted", help="Output directory")
    parser.add_argument("--top_k", type=int, default=9, help="Number of keyframes to extract")
    parser.add_argument("--fps", type=int, default=5, help="Target FPS for sampling")
    
    args = parser.parse_args()

    # Load Model
    model_map = {
        "ResNet50": STAKE_ResNet50,
        "DenseNet121": STAKE_DenseNet121,
        "MobileNetV2": STAKE_MobileNetV2,
        "EfficientNet": STAKE_EfficientNet
    }
    
    print(f"Initializing {args.model}...")
    model = model_map[args.model]().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    print("Model loaded successfully.")

    # Process Input
    if os.path.isfile(args.input):
        video_paths = [args.input]
    elif os.path.isdir(args.input):
        video_paths = []
        for root, dirs, files in os.walk(args.input):
            for file in files:
                if file.lower().endswith(('.mp4', '.avi', '.mov')):
                    video_paths.append(os.path.join(root, file))
    else:
        print(f"[ERROR] Input path not found: {args.input}")
        return

    print(f"Found {len(video_paths)} videos. Starting extraction...")
    
    for v_path in tqdm(video_paths):
        count = extract_keyframes(model, v_path, args.output, args.top_k, args.fps)
        if count:
            tqdm.write(f"[OK] Saved {count} frames for {os.path.basename(v_path)}")

    print("Extraction completed.")

if __name__ == "__main__":
    main()

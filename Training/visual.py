"""
Visualization Script for CIFAKE Models
- CNN (ResNet, VGG, EfficientNet, MobileNet): GradCAM
- ViT, DeiT: Attention Rollout
- Swin: Raw Attention (window attention last layer)
- MaxViT: GradCAM (hybrid CNN-Transformer, có spatial feature map)
"""

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models, transforms, datasets
from PIL import Image
import torch.nn.functional as F

# ================= ARGUMENTS =================
parser = argparse.ArgumentParser()
parser.add_argument('--arch', type=str, required=True,
                    choices=[
                        'resnet50', 'vgg16',
                        'efficientnet_b0', 'mobilenet_v3_large',
                        'vit_b_16', 'deit_b_16_224',
                        'swin_b', 'maxvit_t'
                    ])
parser.add_argument('--aug',  type=str, default='strong', choices=['weak', 'strong'])
parser.add_argument('--data', type=str, default='../data')
parser.add_argument('--gpu',  type=int, default=0)
args = parser.parse_args()

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "visual_results", f"{args.aug}_aug", args.arch)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= METHOD ROUTING =================
# CNN           → GradCAM
# ViT / DeiT    → Attention Rollout
# Swin          → Raw Attention
# MaxViT        → GradCAM  (có CNN feature map)
METHOD_MAP = {
    'resnet50':           'gradcam',
    'vgg16':              'gradcam',
    'efficientnet_b0':    'gradcam',
    'mobilenet_v3_large': 'gradcam',
    'vit_b_16':           'rollout',
    'deit_b_16_224':      'rollout',
    'swin_b':             'raw_attention',
    'maxvit_t':           'gradcam',
}

# ================= MODEL BUILD =================
def build_model(arch):
    """
    Returns (model, target_layer_or_None)
    target_layer chỉ cần cho GradCAM.
    """
    # ---------- CNN ----------
    if arch == 'resnet50':
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m, m.layer4[-1]

    elif arch == 'vgg16':
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, 2)
        return m, m.features[-1]

    elif arch == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        return m, m.features[-1]

    elif arch == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        return m, m.features[-1]

    # ---------- ViT (torchvision) ----------
    elif arch == 'vit_b_16':
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Linear(m.heads.head.in_features, 2)
        return m, None

    # ---------- DeiT — dùng backbone ViT của torchvision ----------
    elif arch == 'deit_b_16_224':
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Linear(m.heads.head.in_features, 2)
        return m, None

    # ---------- Swin-B ----------
    elif arch == 'swin_b':
        m = models.swin_b(weights=None)
        m.head = nn.Linear(m.head.in_features, 2)
        return m, None

    # ---------- MaxViT-T: GradCAM trên last conv stage ----------
    elif arch == 'maxvit_t':
        m = models.maxvit_t(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        # conv_c: Conv2d cuối MBConv của layer cuối, output (B, C, H, W) sạch
        target_layer = m.blocks[-1].layers[-1].layers.MBconv.layers.conv_c
        return m, target_layer

    else:
        raise NotImplementedError(arch)


model, target_layer = build_model(args.arch)

# ================= LOAD CHECKPOINT =================
ckpt_path = os.path.join(
    BASE_DIR, "best_models", f"{args.aug}_aug",
    f"model_best_{args.arch}.pth.tar"
)
ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(ckpt['state_dict'])
model.to(device).eval()
print(f"[INFO] Loaded checkpoint: {ckpt_path}")
print(f"[INFO] Visualization method: {METHOD_MAP[args.arch].upper()}")

# ================= DATA =================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
test_dataset    = datasets.ImageFolder(os.path.join(args.data, 'test'), transform)
selected_images = [test_dataset[i] for i in range(32)]
class_names     = test_dataset.classes   # ['FAKE', 'REAL']

# ======================================================================
#  VISUALIZER 1 — GradCAM  (CNN + MaxViT)
# ======================================================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.gradients  = None
        self.feature_maps = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _, __, output):
        # MaxViT block trả về tuple
        self.feature_maps = output[0] if isinstance(output, tuple) else output

    def _bwd(self, _, __, grad_output):
        g = grad_output[0]
        self.gradients = g

    def generate(self, input_tensor, class_idx):
        model.zero_grad()
        out = model(input_tensor)
        out[0, class_idx].backward()

        feat = self.feature_maps
        grad = self.gradients

        # Swin/MaxViT có thể trả về (B, H, W, C) → chuẩn hóa về (B, C, H, W)
        if feat.dim() == 4 and feat.shape[-1] < feat.shape[1]:
            feat = feat.permute(0, 3, 1, 2)
            grad = grad.permute(0, 3, 1, 2)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * feat).sum(dim=1)
        cam     = torch.relu(cam).squeeze().detach().cpu().numpy()
        cam     = cv2.resize(cam.astype(np.float32), (224, 224))
        cam     = (cam - cam.min()) / (cam.max() + 1e-8)
        return cam


# ======================================================================
#  VISUALIZER 2 — Attention Rollout  (ViT / DeiT)
# ======================================================================
class AttentionRollout:
    """
    Mỗi encoder layer của ViT/DeiT có self_attention trả về
    (context, attn_weight) khi need_weights=True.
    Rollout = tích lũy attention qua tất cả layer kèm residual.
    """
    def __init__(self, model):
        self.attn_maps = []
        for layer in model.encoder.layers:
            layer.self_attention.register_forward_hook(self._hook)

    def _hook(self, _, __, output):
        # torchvision MultiheadAttention: output = (context, attn_weight|None)
        if isinstance(output, tuple) and output[1] is not None:
            self.attn_maps.append(output[1].detach().cpu())

    def generate(self, input_tensor):
        self.attn_maps = []
        with torch.no_grad():
            model(input_tensor)

        if not self.attn_maps:
            # Fallback: torchvision mặc định không trả attn_weight
            # → patch MultiheadAttention để bật need_weights
            raise RuntimeError(
                "No attention maps captured. "
                "See _patch_vit_attention() below."
            )

        # Rollout
        N       = self.attn_maps[0].shape[-1]           # num_tokens
        rollout = torch.eye(N)

        for attn in self.attn_maps:
            attn_avg = attn.mean(dim=1).squeeze(0)       # avg heads → (N, N)
            attn_avg = attn_avg + torch.eye(N)           # residual
            attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
            rollout  = attn_avg @ rollout

        # CLS token (row 0) → patch tokens (1:)
        mask      = rollout[0, 1:].numpy()               # (196,)
        grid_size = int(mask.shape[0] ** 0.5)            # 14
        mask      = mask.reshape(grid_size, grid_size)
        mask      = (mask - mask.min()) / (mask.max() + 1e-8)
        return cv2.resize(mask.astype(np.float32), (224, 224))


def _patch_vit_attention(model):
    """
    torchvision ViT tắt need_weights mặc định để tăng tốc.
    Patch lại để bật trả về attention weight.
    """
    import types

    for layer in model.encoder.layers:
        mha = layer.self_attention

        original_forward = mha.forward

        def make_forward(orig):
            def forward(self, query, key, value,
                        key_padding_mask=None,
                        need_weights=True,          # ← bật lên
                        attn_mask=None,
                        average_attn_weights=True,
                        is_causal=False):
                return orig(
                    query, key, value,
                    key_padding_mask=key_padding_mask,
                    need_weights=True,
                    attn_mask=attn_mask,
                    average_attn_weights=average_attn_weights,
                    is_causal=is_causal,
                )
            return forward

        mha.forward = types.MethodType(make_forward(original_forward), mha)


# ======================================================================
#  VISUALIZER 3 — Raw Attention  (Swin-B)
# ======================================================================
class SwinRawAttention:
    """
    Torchvision 0.20 ShiftedWindowAttention không expose attention weight.
    Thay thế: dùng output feature map (B, H, W, C) của last attention block,
    average qua channels → spatial importance map 7×7.
    """
    def __init__(self, model):
        self.feature_map = None
        # Hook vào ShiftedWindowAttention của last block
        model.features[-1][-1].attn.register_forward_hook(self._hook)

    def _hook(self, _, __, output):
        # output: (B, H, W, C) = (1, 7, 7, 1024)
        self.feature_map = output.detach().cpu()

    def generate(self, input_tensor):
        self.feature_map = None
        with torch.no_grad():
            model(input_tensor)

        if self.feature_map is None:
            raise RuntimeError("Hook không capture được output.")

        feat = self.feature_map          # (1, 7, 7, 1024)

        # Average qua channel → (7, 7) spatial importance
        mask = feat.squeeze(0)           # (7, 7, 1024)
        mask = mask.mean(dim=-1)         # (7, 7)
        mask = mask.numpy()

        # Normalize
        mask = (mask - mask.min()) / (mask.max() + 1e-8)

        # Upsample về 224×224
        return cv2.resize(mask.astype(np.float32), (224, 224),
                          interpolation=cv2.INTER_CUBIC)


# ======================================================================
#  INSTANTIATE CORRECT VISUALIZER
# ======================================================================
method = METHOD_MAP[args.arch]

if method == 'gradcam':
    visualizer = GradCAM(model, target_layer)

elif method == 'rollout':
    _patch_vit_attention(model)      # bật need_weights trước
    visualizer = AttentionRollout(model)

elif method == 'raw_attention':
    visualizer = SwinRawAttention(model)

print(f"[INFO] Visualizer ready: {visualizer.__class__.__name__}")


# ======================================================================
#  HELPER — DENORMALIZE
# ======================================================================
_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])

def denormalize(tensor):
    img = tensor.permute(1, 2, 0).numpy()
    img = np.clip(_STD * img + _MEAN, 0, 1)
    return img


# ======================================================================
#  HELPER — RENDER ONE SAMPLE
# ======================================================================
def render_one(image_tensor, label, idx):
    input_tensor = image_tensor.unsqueeze(0).to(device)

    # Prediction (no_grad cho forward, grad chỉ cần trong GradCAM.generate)
    with torch.no_grad():
        logits = model(input_tensor)
        pred   = torch.argmax(logits, dim=1).item()
        prob   = torch.softmax(logits, dim=1)[0, pred].item()

    # Heatmap
    if method == 'gradcam':
        cam = visualizer.generate(input_tensor, pred)
    else:
        cam = visualizer.generate(input_tensor)

    img = denormalize(image_tensor)

    # Overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = np.clip(img * 0.5 + heatmap * 0.5, 0, 1)

    # Label bar (ground-truth vs prediction)
    # gt_name   = class_names[label]
    # pred_name = class_names[pred]
    # correct   = (label == pred)
    # bar_color = (0, 200, 0) if correct else (220, 0, 0)  
    
    def add_label_bar(arr_uint8, text, color):
        bar = np.full((24, arr_uint8.shape[1], 3), color, dtype=np.uint8)
        cv2.putText(bar, text, (4, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return np.vstack([arr_uint8, bar])

    orig_u8    = (img     * 255).astype(np.uint8)
    overlay_u8 = (overlay * 255).astype(np.uint8)

    # orig_u8    = add_label_bar(orig_u8,    f"GT: {gt_name}",              bar_color)
    # overlay_u8 = add_label_bar(overlay_u8, f"Pred: {pred_name} {prob:.2f}", bar_color)

    combined = np.concatenate([orig_u8, overlay_u8], axis=1)

    save_path = os.path.join(OUTPUT_DIR, f"{args.arch}_vis_{idx:03d}.png")
    Image.fromarray(combined).save(save_path)


# ======================================================================
#  MAIN LOOP
# ======================================================================
for idx, (image, label) in enumerate(selected_images):
    render_one(image, label, idx)
    if (idx + 1) % 8 == 0:
        print(f"  [{idx+1}/32] done")

print(f"[INFO] Saved 32 images → {OUTPUT_DIR}")

# ======================================================================
#  BUILD 8×4 GRID
# ======================================================================
PADDING, BORDER = 8, 3
grid_images = []

for idx in range(32):
    p = os.path.join(OUTPUT_DIR, f"{args.arch}_vis_{idx:03d}.png")
    if not os.path.exists(p):
        continue
    img = np.array(Image.open(p).convert("RGB"))
    img = cv2.copyMakeBorder(img, BORDER, BORDER, BORDER, BORDER,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    img = cv2.copyMakeBorder(img, PADDING, PADDING, PADDING, PADDING,
                             cv2.BORDER_CONSTANT, value=(200, 200, 200))
    grid_images.append(img)

if grid_images:
    NUM_ROWS, NUM_COLS = 8, 4
    h, w, c = grid_images[0].shape
    rows = []
    for r in range(NUM_ROWS):
        row_imgs = grid_images[r * NUM_COLS:(r + 1) * NUM_COLS]
        while len(row_imgs) < NUM_COLS:
            row_imgs.append(np.ones((h, w, c), dtype=np.uint8) * 200)
        rows.append(np.concatenate(row_imgs, axis=1))

    final_grid = np.concatenate(rows, axis=0)
    grid_path  = os.path.join(OUTPUT_DIR,
                              f"{args.arch}_grid_{NUM_ROWS}x{NUM_COLS}.png")
    Image.fromarray(final_grid).save(grid_path)
    print(f"[INFO] Grid saved → {grid_path}")

print("[INFO] Done.")
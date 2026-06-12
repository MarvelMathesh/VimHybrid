"""VimHybrid inference script — hierarchical 6-class + KNN-OOD rejection.

Usage:
    python infer.py img1.jpg img2.png ...
    python infer.py *.jpg
"""
import contextlib
import os, sys, math, time
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# ---- Mamba3 import ----
try:
    from mamba_ssm import Mamba3
    MAMBA3_OK = True
except ImportError:
    MAMBA3_OK = False

# ---------------------------------------------------------------------------
# Architecture  (must match train.py exactly)
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class MBConv(nn.Module):
    def __init__(self, in_c, out_c, stride=1, expand=4, use_se=True, se_r=4, drop_path=0.0):
        super().__init__()
        hidden = in_c * expand
        self.use_res = (stride == 1 and in_c == out_c)
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(in_c, hidden, 1, 1, 0, bias=False),
                       nn.BatchNorm2d(hidden), nn.SiLU(inplace=True)]
        layers += [nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
                   nn.BatchNorm2d(hidden), nn.SiLU(inplace=True)]
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Conv2d(hidden, out_c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_c),
        )
        # SE on expanded (hidden) channels BEFORE projection; None when disabled
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, max(1, hidden // se_r), 1, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(1, hidden // se_r), hidden, 1, 1, 0),
            nn.Sigmoid(),
        ) if use_se else None
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        features = self.conv(x)
        if self.se is not None:          # SE before projection
            features = features * self.se(features)
        out = self.proj(features)
        if self.use_res:
            out = x + self.drop_path(out)
        return out


class _RefSSM(nn.Module):
    """Pure-PyTorch Mamba3-compatible SSM (fallback when Triton kernel unavailable)."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, headdim=32, **kw):
        super().__init__()
        self.d_model, self.d_state, self.expand = d_model, d_state, expand
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.headdim = headdim
        self.nheads  = self.d_inner // headdim
        self.dt_rank = max(1, d_model // 16)
        self.in_proj  = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d   = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                  padding=d_conv - 1, groups=self.d_inner)
        self.x_proj   = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj  = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A)); self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner)); self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        with torch.no_grad():
            dt = torch.exp(torch.rand(self.d_inner) *
                           (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.act = nn.SiLU()

    def forward(self, x):
        B, L, D = x.shape
        zx = self.in_proj(x); z, x = zx.chunk(2, dim=-1)
        x = x.transpose(1, 2)
        u = self.act(self.conv1d(x)[..., :L])
        x = u.transpose(1, 2)
        x_dbl = self.x_proj(x)
        dt, Bp, Cp = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        h = x.view(B, L, self.nheads, self.headdim)
        dB = dt.unsqueeze(-1) * Bp.unsqueeze(-2)
        state = h.new_zeros(B, self.nheads, self.headdim, self.d_state)
        ys = []
        for t in range(L):
            dA_t = torch.exp(dt[:, t].view(B, self.nheads, self.headdim, 1) *
                             A.view(self.nheads, self.headdim, self.d_state))
            dB_t = dB[:, t].view(B, self.nheads, self.headdim, self.d_state) * \
                   x[:, t].view(B, self.nheads, self.headdim, 1)
            state = state * dA_t + dB_t
            ys.append((state * Cp[:, t].view(B, 1, 1, self.d_state)).sum(-1))
        y_ssm = torch.stack(ys, dim=1).reshape(B, L, self.d_inner)
        y = (y_ssm + self.D * x) * self.act(z)
        return self.out_proj(y)


class RoPE2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, H, W):
        B, L, D = x.shape
        device, dtype = x.device, x.dtype
        y_coords = torch.arange(H, device=device, dtype=torch.float32)
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        sinusoid_y = torch.ger(y_coords, self.inv_freq)
        sinusoid_x = torch.ger(x_coords, self.inv_freq)
        sin_y = sinusoid_y.unsqueeze(1).repeat(1, W, 1).view(L, -1)
        sin_x = sinusoid_x.unsqueeze(0).repeat(H, 1, 1).view(L, -1)
        emb = torch.cat([sin_y, sin_x], dim=-1)
        cos_emb = torch.cos(emb).repeat(1, 2).to(dtype)
        sin_emb = torch.sin(emb).repeat(1, 2).to(dtype)
        x_rot = torch.cat([-x[..., D // 2:], x[..., :D // 2]], dim=-1)
        return x * cos_emb.unsqueeze(0) + x_rot * sin_emb.unsqueeze(0)


class AlternatingMamba3Block(nn.Module):
    def __init__(self, dim, scan_type="horizontal", d_state=32, expand=2, headdim=32,
                 drop_path=0.1, rope_fraction=0.5, use_outproj_norm=True, use_mamba3=True):
        super().__init__()
        self.scan_type = scan_type
        self.norm   = nn.LayerNorm(dim)
        self.rope2d = RoPE2D(dim)
        self.use_mamba3 = use_mamba3 and MAMBA3_OK
        if self.use_mamba3:
            kw = dict(d_model=dim, d_state=d_state, expand=expand, headdim=headdim,
                      is_mimo=False, rope_fraction=rope_fraction,
                      is_outproj_norm=use_outproj_norm)
            self.mamba_fwd = Mamba3(**kw)
            self.mamba_bwd = Mamba3(**kw)
        else:
            kw = dict(d_state=d_state, expand=expand, headdim=headdim)
            self.mamba_fwd = _RefSSM(dim, **kw)
            self.mamba_bwd = _RefSSM(dim, **kw)
        self.drop_path = DropPath(drop_path)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-3))

    def forward(self, x):
        B, L, D = x.shape
        H = int(round(math.sqrt(L))); W = L // H
        assert H * W == L
        x_norm = self.norm(x)
        x_rope = self.rope2d(x_norm, H, W)
        if self.scan_type == "horizontal":
            y_fwd = self.mamba_fwd(x_rope)
            y_bwd = self.mamba_bwd(x_rope.flip(1)).flip(1)
            fused = y_fwd + y_bwd
        elif self.scan_type == "vertical":
            x_2d = x_rope.view(B, H, W, D).transpose(1, 2).reshape(B, L, D)
            y_fwd = self.mamba_fwd(x_2d)
            y_bwd = self.mamba_bwd(x_2d.flip(1)).flip(1)
            fused = y_fwd + y_bwd
            fused = fused.view(B, W, H, D).transpose(1, 2).reshape(B, L, D)
        else:
            raise ValueError(f"Unknown scan_type: {self.scan_type}")
        return x + self.drop_path(self.gamma * fused)


class StackedConvStem(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.SiLU(inplace=True),
        )
    def forward(self, x): return self.stem(x)


class VimHybrid(nn.Module):
    def __init__(self, num_classes=6, dim=192, d_state=32, expand=2, headdim=32,
                 drop_path=0.1, return_features=False, use_mamba3=True):
        super().__init__()
        self.return_features = return_features
        self.dim = dim
        self.stem   = StackedConvStem(3, 64)
        self.stage1 = nn.Sequential(
            MBConv(64,  128, stride=2, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.25),
        )
        self.stage2 = nn.Sequential(
            MBConv(128, 192, stride=2, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path * 0.50),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(192, dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(dim), nn.SiLU(inplace=True),
        )
        self.s1_proj = nn.Sequential(
            nn.Conv2d(128, dim, 1, bias=False),
            nn.BatchNorm2d(dim), nn.SiLU(inplace=True),
        )
        self.s1_down    = nn.AvgPool2d(2, 2)
        self.pos_embed  = nn.Parameter(torch.zeros(1, dim, 14, 14))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.ssm_blocks = nn.Sequential(
            AlternatingMamba3Block(dim, "horizontal", d_state=d_state, expand=expand,
                                   headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "vertical",   d_state=d_state, expand=expand,
                                   headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "horizontal", d_state=d_state, expand=expand,
                                   headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "vertical",   d_state=d_state, expand=expand,
                                   headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
        )
        self.norm      = nn.LayerNorm(dim)
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.SiLU(inplace=True),
        )
        self.dropout = nn.Dropout(0.2)
        self.head    = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.zeros_(m.bias); nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward_features(self, x):
        x  = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        x  = self.proj(s2)
        x  = x + self.s1_down(self.s1_proj(s1))       # FPN skip
        pe = F.interpolate(self.pos_embed, size=x.shape[-2:],
                           mode="bilinear", align_corners=False)
        x  = x + pe
        B, C, H, W = x.shape
        x  = x.flatten(2).transpose(1, 2)
        x  = self.ssm_blocks(x)
        return x, (H, W)

    def forward(self, x):
        x, _ = self.forward_features(x)
        x = self.norm(x)
        x_mean = x.mean(dim=1)
        x_max  = x.max(dim=1)[0]
        x_pool = torch.cat([x_mean, x_max], dim=-1)
        x_pool = self.pool_proj(x_pool)
        if self.return_features:
            return x_pool                   # [B, dim]  — raw pool features
        x_pool = self.dropout(x_pool)
        return self.head(x_pool)            # [B, num_classes]

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
IMG_SIZE = 224
RESIZE   = 255          # int(224 * 1.1428)

_preproc = A.Compose([
    A.LongestMaxSize(max_size=RESIZE),
    A.PadIfNeeded(min_height=RESIZE, min_width=RESIZE, border_mode=0, fill=0),
    A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ToTensorV2(),
])

CLASS_NAMES    = ["civilian", "military"]
SUBCLASS_NAMES = [
    "civilian car", "civilian aircraft",
    "military truck", "military tank", "military aircraft", "military helicopter",
]

# Ground truth annotation mapping for the user's custom test images
CUSTOM_TEST_GT = {
    "bottle.jpg": {"is_ood": True},
    "watch.jpg": {"is_ood": True},
    "cat.jpg": {"is_ood": True},
    "land.jpeg": {"is_ood": True},
    "land2.jpeg": {"is_ood": True},
    "key.jpg": {"is_ood": True},
    "robot.jpeg": {"is_ood": True},
    "tank.jpg": {"is_ood": False, "sub_idx": 3, "class_name": "military tank"},
    "tank2.jpeg": {"is_ood": False, "sub_idx": 3, "class_name": "military tank"},
    "tank3.jpeg": {"is_ood": False, "sub_idx": 3, "class_name": "military tank"},
    "tank4.jpg": {"is_ood": False, "sub_idx": 3, "class_name": "military tank"},
    "mil_truck.jpg": {"is_ood": False, "sub_idx": 2, "class_name": "military truck"},
    "mil_truck2.jpg": {"is_ood": False, "sub_idx": 2, "class_name": "military truck"},
    "car.jpg": {"is_ood": False, "sub_idx": 0, "class_name": "civilian car"},
    "car2.jpg": {"is_ood": False, "sub_idx": 0, "class_name": "civilian car"},
    "mil_plane.jpg": {"is_ood": False, "sub_idx": 4, "class_name": "military aircraft"},
    "drone.jpg": {"is_ood": False, "sub_idx": 5, "class_name": "military helicopter"},
}

RAW_TO_SUBCLASS = {
    "civilian car": 0,
    "civilian aircraft": 1,
    "military truck": 2,
    "military tank": 3,
    "military aircraft": 4,
    "military helicopter": 5,
}

SUBCLASS_TO_BINARY = {
    0: 0, # civilian car -> civilian
    1: 0, # civilian aircraft -> civilian
    2: 1, # military truck -> military
    3: 1, # military tank -> military
    4: 1, # military aircraft -> military
    5: 1, # military helicopter -> military
}

# Try to load CSV labels if they exist to match dataset images automatically
CSV_LABEL_MAP = {}
for csv_path in [
    "./Military and Civilian Vehicles Classification/Labels/CSV Format/test_labels.csv",
    "./Military and Civilian Vehicles Classification/Labels/CSV Format/train_labels.csv",
]:
    if os.path.exists(csv_path):
        try:
            import pandas as pd
            df = pd.read_csv(csv_path)
            # drop duplicates to keep first label per image, matching train.py
            df = df.drop_duplicates(subset="filename", keep="first")
            for _, row in df.iterrows():
                fn = row["filename"]
                cls = row["class"]
                if cls in RAW_TO_SUBCLASS:
                    sub_idx = RAW_TO_SUBCLASS[cls]
                    CSV_LABEL_MAP[fn] = {
                        "is_ood": False,
                        "sub_idx": sub_idx,
                        "class_name": cls
                    }
        except Exception:
            pass

def get_ground_truth(path):
    fname = os.path.basename(path)
    if fname in CUSTOM_TEST_GT:
        return CUSTOM_TEST_GT[fname]
    if fname in CSV_LABEL_MAP:
        return CSV_LABEL_MAP[fname]
    return None


def clamp_bbox(xmin, ymin, xmax, ymax, W, H, pad_frac=0.10):
    bw, bh = xmax - xmin, ymax - ymin
    pad_w, pad_h = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1 = max(0,      int(xmin) - pad_w)
    y1 = max(0,      int(ymin) - pad_h)
    x2 = min(W,      int(xmax) + pad_w)
    y2 = min(H,      int(ymax) + pad_h)
    return x1, y1, x2, y2

def load_and_preprocess(paths, bboxes=None):
    tensors = []
    for idx, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        W, H = img.size
        
        # Crop if bounding box coordinates are provided and valid
        if bboxes is not None and bboxes[idx] is not None:
            xmin, ymin, xmax, ymax = bboxes[idx]
            if not (math.isnan(xmin) or math.isnan(ymin) or math.isnan(xmax) or math.isnan(ymax)):
                box = clamp_bbox(xmin, ymin, xmax, ymax, W, H, pad_frac=0.10)
                img = img.crop(box)
                
        img_resized = img.resize((RESIZE, RESIZE), Image.BILINEAR)
        arr = np.asarray(img_resized)
        tensors.append(_preproc(image=arr)["image"])
    return torch.stack(tensors)



def compute_knn_distance(query_feats: np.ndarray,
                         train_feats: np.ndarray, k: int = 5) -> np.ndarray:
    """
    L2-normalise both sets, then compute exact Euclidean k-NN distance.
    Returns the distance to the k-th nearest training neighbour per query.
    Consistent with the normalisation applied during calibration in train.py.
    """
    eps = 1e-9
    q = query_feats / np.maximum(np.linalg.norm(query_feats, axis=1, keepdims=True), eps)
    t = train_feats  / np.maximum(np.linalg.norm(train_feats,  axis=1, keepdims=True), eps)
    # ||q - t||^2 = ||q||^2 + ||t||^2 - 2 q·t^T  (unit-normed → ||q||=||t||=1)
    dists_sq = 2.0 - 2.0 * np.dot(q, t.T)
    dists    = np.sqrt(np.maximum(dists_sq, 0.0))
    dists.sort(axis=1)
    idx = min(k - 1, train_feats.shape[0] - 1)
    return dists[:, idx]


def build_model(ckpt_path: str, device: torch.device):
    print(f"[load] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd   = ckpt["model"] if "model" in ckpt else ckpt

    # Handle DDP 'module.' prefix
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}

    mdl = VimHybrid(num_classes=6, dim=192, d_state=32, expand=2,
                    headdim=32, drop_path=0.1, use_mamba3=True)
    mdl.load_state_dict(sd, strict=True)
    n = sum(p.numel() for p in mdl.parameters())
    print(f"[load] params: {n / 1e6:.3f} M")

    # Retrieve best F1 metric using the saved training configuration key
    best_f1          = ckpt.get("best_f1_bin_macro", ckpt.get("best_f1m_bin", float("nan")))
    calibrated_theta = ckpt.get("best_theta", 0.5)
    train_features   = ckpt.get("train_features", None)   # raw (unnormalized)
    train_labels     = ckpt.get("train_labels",   None)
    best_tau_knn     = ckpt.get("best_tau_knn",   None)   # in L2-normalised space
    calibrated_tau_e = ckpt.get("best_tau_e",     None)   # legacy energy threshold
    val_acc_bin      = ckpt.get("best_acc_bin",   None)
    val_acc_sub      = ckpt.get("best_acc_sub",   None)

    print(f"[load] best EMA F1-macro binary at save: {best_f1:.4f}")
    if val_acc_bin is not None and val_acc_sub is not None:
        print(f"[load] best validation accuracy: binary={val_acc_bin:.4f} subclass={val_acc_sub:.4f}")
    print(f"[load] calibrated threshold theta at save: {calibrated_theta:.2f}")
    if train_features is not None and best_tau_knn is not None:
        print(f"[load] KNN-OOD reference database loaded: {train_features.shape[0]} samples")
        print(f"[load] calibrated KNN threshold tau_knn: {best_tau_knn:.4f}")
    else:
        print("[load] WARNING: No KNN-OOD database in checkpoint.")
        if calibrated_tau_e is not None:
            print(f"[load] Fallback energy threshold tau_e: {calibrated_tau_e:.4f}")

    return (mdl.to(device).eval(),
            calibrated_theta, train_features, train_labels,
            best_tau_knn, calibrated_tau_e)


def compute_energy(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    return -T * torch.logsumexp(logits / T, dim=-1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="VimHybrid inference script")
    parser.add_argument("images", nargs="*", help="Image files to run inference on")
    parser.add_argument("--csv", type=str, default=None, help="CSV file containing filenames to evaluate")
    parser.add_argument("--img_dir", type=str, default="./Military and Civilian Vehicles Classification/Images", help="Directory where CSV images are stored")
    parser.add_argument("--verbose", action="store_true", help="Print details for every single image in bulk mode")
    parser.add_argument("--no_crop", action="store_true", help="Disable bounding box cropping even if coordinates are present in the CSV")
    args = parser.parse_args()

    bboxes = None
    if args.csv:
        if not os.path.exists(args.csv):
            print(f"Error: CSV file not found at {args.csv}")
            sys.exit(1)
        try:
            import pandas as pd
            df = pd.read_csv(args.csv)
            # drop duplicates to keep first label per image, matching train.py
            df = df.drop_duplicates(subset="filename", keep="first")
            paths = []
            bboxes = []
            has_bbox = all(c in df.columns for c in ["xmin", "ymin", "xmax", "ymax"]) and not args.no_crop
            for _, row in df.iterrows():
                p = os.path.join(args.img_dir, row["filename"])
                if os.path.exists(p):
                    paths.append(p)
                    if has_bbox:
                        bboxes.append((float(row["xmin"]), float(row["ymin"]), float(row["xmax"]), float(row["ymax"])))
                    else:
                        bboxes.append(None)
            if len(paths) == 0:
                print(f"Error: No valid images found in img_dir {args.img_dir} from CSV {args.csv}")
                sys.exit(1)
            print(f"Loaded {len(paths)} valid images from {args.csv} (Bbox cropping: {has_bbox})")
            if not has_bbox:
                bboxes = None
        except Exception as e:
            print(f"Error reading CSV file: {e}")
            sys.exit(1)
    else:
        paths = args.images
        if len(paths) == 0:
            print("Usage: infer.py <image1> [image2 ...] or infer.py --csv <csv_file>")
            sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enable mixed precision (BF16) if supported on target device
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx  = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16 else contextlib.nullcontext())

    ckpt_path = "./vimhybrid_runs/vimhybrid_best.pt"
    model, theta, train_features, train_labels, tau_knn, tau_e = \
        build_model(ckpt_path, device)

    t0 = time.perf_counter()
    
    # Process in batches to prevent GPU OOM
    batch_size = 64
    probs_list = []
    p_mil_list = []
    feats_list = []
    energies_list = []

    verbose = args.verbose or (len(paths) <= 30)
    if not verbose:
        print(f"Running inference on {len(paths)} images in batches of {batch_size}...")

    for start_idx in range(0, len(paths), batch_size):
        batch_paths = paths[start_idx : start_idx + batch_size]
        batch_bboxes = bboxes[start_idx : start_idx + batch_size] if bboxes is not None else None
        if not verbose:
            print(f"  [batch] {start_idx + len(batch_paths)}/{len(paths)} processed...")
        
        x_batch = load_and_preprocess(batch_paths, batch_bboxes).to(device)
        
        with torch.inference_mode(), amp_ctx:
            model.return_features = True
            feats_batch = model(x_batch)                            # [B, dim]
            model.return_features = False
            logits_batch = model.head(feats_batch)                  # [B, 6]  (no dropout in eval)

        logits_cpu = logits_batch.float().cpu()
        feats_cpu  = feats_batch.float().cpu().numpy()

        # Binary probability via logsumexp decomposition (numerically equivalent to
        # summing softmax probs; avoids a full softmax just for the binary decision)
        lse_mil = torch.logsumexp(logits_cpu[:, 2:], dim=-1)
        lse_civ = torch.logsumexp(logits_cpu[:, :2], dim=-1)
        p_mil_batch   = torch.sigmoid(lse_mil - lse_civ).numpy()

        probs_batch = F.softmax(logits_cpu, dim=-1).numpy()
        energies_batch  = compute_energy(logits_cpu).numpy()

        probs_list.append(probs_batch)
        p_mil_list.append(p_mil_batch)
        feats_list.append(feats_cpu)
        energies_list.append(energies_batch)

    probs_all = np.concatenate(probs_list, axis=0)
    p_mil = np.concatenate(p_mil_list, axis=0)
    feats_all = np.concatenate(feats_list, axis=0)
    energies = np.concatenate(energies_list, axis=0)

    # KNN-OOD distances (L2-normalised space, consistent with calibration)
    knn_distances = None
    if train_features is not None and tau_knn is not None:
        knn_distances = compute_knn_distance(feats_all, train_features, k=5)

    dt = (time.perf_counter() - t0) * 1000
    print()

    # Metrics tracking for ground truth analysis
    labeled_count = 0
    id_count = 0
    ood_count = 0
    
    ood_correct = 0
    ood_false_accept = 0
    
    id_correct_accept = 0
    id_false_reject = 0
    
    bin_correct = 0
    sub_correct = 0

    for i, p in enumerate(paths):
        fname = os.path.basename(p)
        pm    = float(p_mil[i])
        gt    = get_ground_truth(p)

        # --- OOD gate ---
        is_ood = False
        if knn_distances is not None:
            dist = float(knn_distances[i])
            if dist > tau_knn:
                is_ood = True
                reason_str = f"reason=knn  dist={dist:.4f} (τ={tau_knn:.4f})"
        elif tau_e is not None:
            eng = float(energies[i])
            if eng > tau_e:
                is_ood = True
                reason_str = f"reason=energy  energy={eng:.4f} (τ={tau_e:.4f})"

        # Ground truth logging / tracking
        gt_str = ""
        if gt is not None:
            labeled_count += 1
            if gt["is_ood"]:
                ood_count += 1
                if is_ood:
                    ood_correct += 1
                    gt_str = "  \033[94m[True: OOD] (CORRECT REJECTION)\033[0m"
                else:
                    ood_false_accept += 1
                    gt_str = "  \033[93m[True: OOD] (FALSE ACCEPTANCE)\033[0m"
            else:
                id_count += 1
                true_cls_name = gt["class_name"]
                if is_ood:
                    id_false_reject += 1
                    gt_str = f"  \033[93m[True: {true_cls_name}] (FALSE REJECTION)\033[0m"
                # Else handled in classification block

        if is_ood:
            if verbose:
                print(f"  REJECT -> unknown/OOD  {reason_str}{gt_str}  | {fname}")
            continue

        # --- Classification ---
        dist_str = (f"dist={float(knn_distances[i]):.4f}"
                    if knn_distances is not None
                    else f"energy={float(energies[i]):.4f}")

        if pm >= theta:
            pred_bin = 1
            sub_idx  = 2 + int(np.argmax(probs_all[i, 2:]))
            cls_str  = f"MIL -> {SUBCLASS_NAMES[sub_idx]:<25}"
            color    = "\033[91m"
            p_bin    = pm
        else:
            pred_bin = 0
            sub_idx  = int(np.argmax(probs_all[i, :2]))
            cls_str  = f"CIV -> {SUBCLASS_NAMES[sub_idx]:<25}"
            color    = "\033[92m"
            p_bin    = 1.0 - pm

        p_sub = float(probs_all[i, sub_idx])

        if gt is not None and not gt["is_ood"]:
            id_correct_accept += 1
            true_sub = gt["sub_idx"]
            true_bin = SUBCLASS_TO_BINARY[true_sub]
            true_cls_name = gt["class_name"]
            
            bin_match = (pred_bin == true_bin)
            sub_match = (sub_idx == true_sub)
            
            if sub_match:
                sub_correct += 1
                bin_correct += 1
                gt_str = f"  \033[92m[True: {true_cls_name}] (CORRECT)\033[0m"
            elif bin_match:
                bin_correct += 1
                gt_str = f"  \033[93m[True: {true_cls_name}] (Binary CORRECT, Subclass INCORRECT)\033[0m"
            else:
                gt_str = f"  \033[91m[True: {true_cls_name}] (INCORRECT)\033[0m"

        if verbose:
            print(f"{color}{cls_str}\033[0m P(bin)={p_bin:.4f}  P(sub)={p_sub:.4f}  {dist_str}{gt_str}  | {fname}")

    n_valid = sum(1 for p in paths if os.path.exists(p))
    print(f"\n{n_valid} image(s) in {dt:.0f} ms")

    if labeled_count > 0:
        print("\n" + "="*70)
        print(" BATCH EVALUATION SUMMARY (GROUND TRUTH)")
        print("="*70)
        print(f"Total Labeled Images: {labeled_count}")
        print(f"  - In-Distribution (ID):      {id_count}")
        print(f"  - Out-of-Distribution (OOD): {ood_count}")
        print("-"*70)
        
        if ood_count > 0:
            ood_acc = (ood_correct / ood_count) * 100
            print(f"OOD Rejection Accuracy:          {ood_correct}/{ood_count} ({ood_acc:.2f}%)")
            print(f"  - Correctly Rejected:          {ood_correct}")
            print(f"  - Falsely Accepted:            {ood_false_accept}")
            
        if id_count > 0:
            id_acc = (id_correct_accept / id_count) * 100
            print(f"ID Acceptance Accuracy:          {id_correct_accept}/{id_count} ({id_acc:.2f}%)")
            print(f"  - Correctly Accepted:          {id_correct_accept}")
            print(f"  - Falsely Rejected (as OOD):   {id_false_reject}")
            
            if id_correct_accept > 0:
                bin_acc_acc = (bin_correct / id_correct_accept) * 100
                sub_acc_acc = (sub_correct / id_correct_accept) * 100
                bin_acc_all = (bin_correct / id_count) * 100
                sub_acc_all = (sub_correct / id_count) * 100
                print("-"*70)
                print("Classification Accuracy (Among Accepted ID Images):")
                print(f"  - Binary Accuracy:             {bin_correct}/{id_correct_accept} ({bin_acc_acc:.2f}%)")
                print(f"  - Subclass Accuracy:           {sub_correct}/{id_correct_accept} ({sub_acc_acc:.2f}%)")
                print("Classification Accuracy (Overall, Rejections counted as Incorrect):")
                print(f"  - Binary Accuracy:             {bin_correct}/{id_count} ({bin_acc_all:.2f}%)")
                print(f"  - Subclass Accuracy:           {sub_correct}/{id_count} ({sub_acc_all:.2f}%)")
            else:
                print("\nNo ID images were accepted; classification accuracy cannot be calculated.")
        print("="*70)


if __name__ == "__main__":
    main()

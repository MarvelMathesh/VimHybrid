# Complete training script for the VimHybrid hierarchical classifier.

import os, sys, math, time, json, random, copy, warnings, contextlib
from pathlib import Path
from collections import Counter, OrderedDict
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, classification_report,
                             balanced_accuracy_score, roc_curve)

# ---- environment flags ----
ON_KAGGLE = os.path.exists("/kaggle/input")
SMOKE = bool(int(os.environ.get("SMOKE", "0"))) or (not ON_KAGGLE and not torch.cuda.is_available())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"ON_KAGGLE = {ON_KAGGLE}")
print(f"SMOKE     = {SMOKE}")
print(f"Device    = {DEVICE}")
if torch.cuda.is_available():
    print(f"Capability = {torch.cuda.get_device_capability(0)}  |  Name = {torch.cuda.get_device_name(0)}")
print(f"torch     = {torch.__version__}")

# ---- mamba-3 SISO import ----
try:
    from mamba_ssm import Mamba3
    MAMBA3_OK = True
    print("Mamba3 (SISO Triton) imported OK")
except Exception as e:
    MAMBA3_OK = False
    print("Mamba3 NOT available -> reference PyTorch SSM will be used:", e)

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(f"USE_BF16  = {USE_BF16}")

# ---- determinism ----
def seed_everything(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
seed_everything(42)

# ---- Resolve dataset paths ----
DATA_ROOT = "./Military and Civilian Vehicles Classification"

assert os.path.isdir(os.path.join(DATA_ROOT, "Images")), f"Could not find dataset root at {DATA_ROOT}"
IMG_DIR   = os.path.join(DATA_ROOT, "Images")
CSV_DIR   = os.path.join(DATA_ROOT, "Labels", "CSV Format")
TRAIN_CSV = os.path.join(CSV_DIR, "train_labels.csv")
TEST_CSV  = os.path.join(CSV_DIR, "test_labels.csv")

WORK_DIR = "./vimhybrid_runs"
os.makedirs(WORK_DIR, exist_ok=True)

print("DATA_ROOT =", DATA_ROOT)
print("IMG_DIR   =", IMG_DIR)
print("TRAIN_CSV =", TRAIN_CSV)
print("TEST_CSV  =", TEST_CSV)
print("WORK_DIR  =", WORK_DIR)

# ---- Class Hierarchical Mapping ----
RAW_TO_SUBCLASS = {
    "civilian car":        0,
    "civilian aircraft":   1,
    "military truck":      2,
    "military tank":       3,
    "military aircraft":   4,
    "military helicopter": 5,
}

SUBCLASS_TO_BINARY = {
    0: 0, # civilian
    1: 0, # civilian
    2: 1, # military
    3: 1, # military
    4: 1, # military
    5: 1, # military
}

BINARY_NAMES = ["civilian", "military"]
SUBCLASS_NAMES = [
    "civilian car",
    "civilian aircraft",
    "military truck",
    "military tank",
    "military aircraft",
    "military helicopter"
]

train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

train_df = train_df.drop_duplicates(subset="filename", keep="first").reset_index(drop=True)
test_df  = test_df.drop_duplicates(subset="filename",  keep="first").reset_index(drop=True)

# Add binary mapping helper for reporting
train_df["label"] = train_df["class"].map(RAW_TO_SUBCLASS).map(SUBCLASS_TO_BINARY)
test_df["label"]  = test_df["class"].map(RAW_TO_SUBCLASS).map(SUBCLASS_TO_BINARY)

def _file_exists(fn): return os.path.exists(os.path.join(IMG_DIR, fn))
mask_tr = train_df["filename"].apply(_file_exists)
mask_te = test_df["filename"].apply(_file_exists)
train_df = train_df[mask_tr].reset_index(drop=True)
test_df  = test_df[mask_te].reset_index(drop=True)

# Stratified Split (85% Train, 10% Val, 5% Calibration)
sss_temp = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
idx_tr, idx_temp = next(sss_temp.split(train_df.index, train_df["label"]))
df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
df_temp = train_df.iloc[idx_temp].reset_index(drop=True)

# Split 15% temp into 10% val (2/3 of temp) and 5% cal (1/3 of temp)
sss_val_cal = StratifiedShuffleSplit(n_splits=1, test_size=1/3, random_state=42)
idx_val, idx_cal = next(sss_val_cal.split(df_temp.index, df_temp["label"]))
df_va = df_temp.iloc[idx_val].reset_index(drop=True)
df_cal = df_temp.iloc[idx_cal].reset_index(drop=True)
df_te = test_df.reset_index(drop=True)

# ---- Helper for bounding box crop ----
def clamp_bbox(xmin, ymin, xmax, ymax, W, H, pad_frac=0.10):
    bw, bh = xmax - xmin, ymax - ymin
    pad_w, pad_h = int(round(bw * pad_frac)), int(round(bh * pad_frac))
    x1 = max(0,      int(xmin) - pad_w)
    y1 = max(0,      int(ymin) - pad_h)
    x2 = min(W - 1,  int(xmax) + pad_w)
    y2 = min(H - 1,  int(ymax) + pad_h)
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return None
    return x1, y1, x2, y2

# ---- Dataset ----
class VimHybridDataset(Dataset):
    def __init__(self, df, img_dir, out_size=224, transform=None,
                 bbox_pad_frac=0.10, return_label=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.out_size = out_size
        self.transform = transform
        self.bbox_pad_frac = bbox_pad_frac
        self.return_label = return_label
        self._valid_idx = []
        for i in range(len(self.df)):
            if os.path.exists(os.path.join(img_dir, self.df.iloc[i]["filename"])):
                self._valid_idx.append(i)

    def __len__(self):
        return len(self._valid_idx)

    def __getitem__(self, k):
        i = self._valid_idx[k]
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.img_dir, row["filename"])).convert("RGB")
        W, H = img.size
        box = clamp_bbox(row["xmin"], row["ymin"], row["xmax"], row["ymax"],
                         W, H, pad_frac=self.bbox_pad_frac)
        if box is not None:
            x1, y1, x2, y2 = box
            img_crop = img.crop(box)
        else:
            x1, y1, x2, y2 = 0, 0, W, H
            img_crop = img
            
        scale = 1.1428
        img_crop = img_crop.resize((int(self.out_size * scale), int(self.out_size * scale)),
                                    Image.BILINEAR)
        img_arr = np.asarray(img_crop)
        if self.transform is not None:
            img_arr = self.transform(image=img_arr)["image"]
            
        if self.return_label:
            sub_label = RAW_TO_SUBCLASS[row["class"]]
            bin_label = SUBCLASS_TO_BINARY[sub_label]
            return img_arr, bin_label, sub_label
            
        return img_arr, row["filename"]


# ---- Augmentations ----
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 96 if SMOKE else 224
RESIZE   = int(IMG_SIZE * 1.1428)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

train_tf = A.Compose([
    A.LongestMaxSize(max_size=RESIZE),
    A.PadIfNeeded(min_height=RESIZE, min_width=RESIZE, border_mode=0, fill=0),
    A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.70, 1.00), ratio=(0.85, 1.15)),
    A.HorizontalFlip(p=0.5),
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=(-10, 10),
             shear=(-5, 5), p=0.4, fill=0),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.6),
    A.OneOf([
        A.MotionBlur(blur_limit=5),
        A.GaussianBlur(blur_limit=5),
        A.GaussNoise(std_range=(0.02, 0.10)),
    ], p=0.3),
    A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(8, 24),
                    hole_width_range=(8, 24), p=0.25),
    A.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ToTensorV2(),
])

val_tf = A.Compose([
    A.LongestMaxSize(max_size=RESIZE),
    A.PadIfNeeded(min_height=RESIZE, min_width=RESIZE, border_mode=0, fill=0),
    A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ToTensorV2(),
])

# ---- DataLoaders + WeightedRandomSampler ----
BATCH_SIZE = 16 if SMOKE else 64
NUM_WORKERS = 0 if SMOKE else 2
PIN_MEM = torch.cuda.is_available()

train_ds = VimHybridDataset(df_tr, IMG_DIR, out_size=IMG_SIZE, transform=train_tf)
val_ds   = VimHybridDataset(df_va, IMG_DIR, out_size=IMG_SIZE, transform=val_tf)
cal_ds   = VimHybridDataset(df_cal, IMG_DIR, out_size=IMG_SIZE, transform=val_tf)
test_ds  = VimHybridDataset(df_te, IMG_DIR, out_size=IMG_SIZE, transform=val_tf, return_label=False)

if SMOKE:
    df_tr_small = df_tr.sample(n=min(500, len(df_tr)), random_state=42).reset_index(drop=True)
    df_va_small = df_va.sample(n=min(100, len(df_va)), random_state=42).reset_index(drop=True)
    df_cal_small = df_cal.sample(n=min(50, len(df_cal)), random_state=42).reset_index(drop=True)
    train_ds = VimHybridDataset(df_tr_small, IMG_DIR, out_size=IMG_SIZE, transform=train_tf)
    val_ds   = VimHybridDataset(df_va_small, IMG_DIR, out_size=IMG_SIZE, transform=val_tf)
    cal_ds   = VimHybridDataset(df_cal_small, IMG_DIR, out_size=IMG_SIZE, transform=val_tf)

labels_arr = np.array([RAW_TO_SUBCLASS[r] for r in train_ds.df.iloc[train_ds._valid_idx]["class"]])
class_freq = np.bincount(labels_arr, minlength=6).astype(np.float64)
sample_w   = 1.0 / np.maximum(class_freq[labels_arr], 1.0)
sampler = WeightedRandomSampler(
    weights=torch.from_numpy(sample_w).double(),
    num_samples=len(sample_w),
    replacement=True,
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEM,
                          persistent_workers=(NUM_WORKERS > 0), drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEM,
                        persistent_workers=(NUM_WORKERS > 0))
cal_loader = DataLoader(cal_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEM,
                        persistent_workers=(NUM_WORKERS > 0))
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=PIN_MEM,
                         persistent_workers=(NUM_WORKERS > 0))

# ---- Model Definition ----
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
        if self.se is not None:
            features = features * self.se(features)
        out = self.proj(features)
        if self.use_res:
            out = x + self.drop_path(out)
        return out

class _RefSSM(nn.Module):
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
            dB_t = dB[:, t].view(B, self.nheads, self.headdim, self.d_state) * x[:, t].view(B, self.nheads, self.headdim, 1)
            state = state * dA_t + dB_t
            ys.append((state * Cp[:, t].view(B, 1, 1, self.d_state)).sum(-1))
        y_ssm = torch.stack(ys, dim=1).reshape(B, L, self.d_inner)
        y = (y_ssm + self.D * x) * self.act(z)
        return self.out_proj(y)

class RoPE2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # Use quarter dimensions for row and quarter for col (pairs of cos/sin)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, H, W):
        B, L, D = x.shape
        device = x.device
        dtype = x.dtype
        y_coords = torch.arange(H, device=device, dtype=torch.float32)
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        
        # Outer product for grid frequencies
        sinusoid_y = torch.ger(y_coords, self.inv_freq) # [H, D//4]
        sinusoid_x = torch.ger(x_coords, self.inv_freq) # [W, D//4]
        
        # Expand to 2D grid
        sin_y = sinusoid_y.unsqueeze(1).repeat(1, W, 1).view(L, -1) # [L, D//4]
        sin_x = sinusoid_x.unsqueeze(0).repeat(H, 1, 1).view(L, -1) # [L, D//4]
        
        emb_sin = torch.cat([sin_y, sin_x], dim=-1) # [L, D//2]
        
        cos_emb = torch.cos(emb_sin).repeat(1, 2).to(dtype)   # [L, D]
        sin_emb = torch.sin(emb_sin).repeat(1, 2).to(dtype)   # [L, D]
        
        x_rot = torch.cat([-x[..., D//2:], x[..., :D//2]], dim=-1)
        return x * cos_emb.unsqueeze(0) + x_rot * sin_emb.unsqueeze(0)

class AlternatingMamba3Block(nn.Module):
    def __init__(self, dim, scan_type="horizontal", d_state=32, expand=2, headdim=32, drop_path=0.1, rope_fraction=0.5, use_outproj_norm=True, use_mamba3=True):
        super().__init__()
        self.dim = dim
        self.scan_type = scan_type
        self.norm = nn.LayerNorm(dim)
        self.rope2d = RoPE2D(dim)
        self.use_mamba3 = use_mamba3 and MAMBA3_OK
        if self.use_mamba3:
            kw = dict(d_model=dim, d_state=d_state, expand=expand, headdim=headdim,
                      is_mimo=False, rope_fraction=rope_fraction, is_outproj_norm=use_outproj_norm)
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
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
    def forward(self, x):
        return self.stem(x)

class VimHybrid(nn.Module):
    def __init__(self, num_classes=6, dim=192, d_state=32, expand=2, headdim=32,
                 drop_path=0.1, return_features=False, use_mamba3=True):
        super().__init__()
        self.return_features = return_features
        self.dim = dim

        self.stem = StackedConvStem(in_channels=3, out_channels=64)
        
        self.stage1 = nn.Sequential(
            MBConv(64,  128, stride=2, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.25),
            MBConv(128, 128, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.25),
        )
        
        self.stage2 = nn.Sequential(
            MBConv(128, 192, stride=2, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.50),
            MBConv(192, 192, stride=1, expand=4, use_se=True, se_r=4, drop_path=drop_path*0.50),
        )
        
        self.proj = nn.Sequential(
            nn.Conv2d(192, dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(dim), nn.SiLU(inplace=True),
        )
        
        # FPN skip projections
        self.s1_proj = nn.Sequential(
            nn.Conv2d(128, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True)
        )
        self.s1_down = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, 14, 14))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.ssm_blocks = nn.Sequential(
            AlternatingMamba3Block(dim, "horizontal", d_state=d_state, expand=expand, headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "vertical", d_state=d_state, expand=expand, headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "horizontal", d_state=d_state, expand=expand, headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
            AlternatingMamba3Block(dim, "vertical", d_state=d_state, expand=expand, headdim=headdim, drop_path=drop_path, use_mamba3=use_mamba3),
        )
        
        self.norm    = nn.LayerNorm(dim)
        
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True)
        )
        
        self.dropout = nn.Dropout(0.2)
        self.head    = nn.Linear(dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.zeros_(m.bias); nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward_features(self, x):
        x = self.stem(x)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        x = self.proj(s2)
        
        # FPN skip fusion
        x = x + self.s1_down(self.s1_proj(s1))
        
        pe = F.interpolate(self.pos_embed, size=x.shape[-2:],
                           mode="bilinear", align_corners=False)
        x = x + pe
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.ssm_blocks(x)
        return x, (H, W)

    def forward(self, x):
        x, _ = self.forward_features(x)
        x = self.norm(x)
        
        # GAP + GMP
        x_mean = x.mean(dim=1)
        x_max  = x.max(dim=1)[0]
        x_pool = torch.cat([x_mean, x_max], dim=-1)
        x_pool = self.pool_proj(x_pool)
        
        if self.return_features:
            return x_pool
        x_pool = self.dropout(x_pool)
        return self.head(x_pool)

# Instantiate and print breakdown
model = VimHybrid(
    num_classes=6, dim=192, d_state=32, expand=2, headdim=32,
    drop_path=0.10, use_mamba3=True,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
n_train  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n=== VimHybrid: {n_params/1e6:.3f} M total  ({n_train/1e6:.3f} M trainable) ===")

# Param breakdown
groups = OrderedDict()
for name, p in model.named_parameters():
    g = name.split('.')[0]
    groups[g] = groups.get(g, 0) + p.numel()
for g, n in groups.items():
    print(f"  {g:18s} {n/1e3:8.1f} k")

# Dry forward test
model.eval()
with torch.no_grad():
    dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    out = model(dummy)
    print(f"Dry forward OK -> logits shape {tuple(out.shape)}")

# ---- Mixup and Hierarchical Focal Loss ----
def mixup_subclass(x, y_sub, alpha=0.2, num_classes=6, label_smoothing=0.05):
    if alpha <= 0:
        y_oh = F.one_hot(y_sub, num_classes).float()
        y_oh = y_oh * (1 - label_smoothing) + label_smoothing / num_classes
        return x, y_oh
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x.size(0), device=x.device)
    x_m  = lam * x + (1 - lam) * x[perm]
    y_oh = F.one_hot(y_sub, num_classes).float()
    yp   = F.one_hot(y_sub[perm], num_classes).float()
    y_m  = lam * y_oh + (1 - lam) * yp
    y_m  = y_m * (1 - label_smoothing) + label_smoothing / num_classes
    return x_m, y_m

def joint_hierarchical_loss(logits, y_soft_sub, bin_labels, gamma=1.5, beta=1.0):
    probs_sub = F.softmax(logits, dim=-1)
    logprobs_sub = F.log_softmax(logits, dim=-1)
    
    # Binary predictions (summing subclasses)
    p_civ = probs_sub[:, 0] + probs_sub[:, 1]
    p_mil = probs_sub[:, 2] + probs_sub[:, 3] + probs_sub[:, 4] + probs_sub[:, 5]
    probs_bin = torch.stack([p_civ, p_mil], dim=-1)
    probs_bin = torch.clamp(probs_bin, min=1e-7, max=1.0 - 1e-7)
    logprobs_bin = torch.log(probs_bin)
    
    # Binary soft targets
    y_soft_bin = torch.stack([
        y_soft_sub[:, 0] + y_soft_sub[:, 1],
        y_soft_sub[:, 2] + y_soft_sub[:, 3] + y_soft_sub[:, 4] + y_soft_sub[:, 5]
    ], dim=-1)
    
    loss_sub = -(y_soft_sub * logprobs_sub).sum(dim=-1)
    loss_bin = -(y_soft_bin * logprobs_bin).sum(dim=-1)
    
    # Focal weight using hard binary labels (only scales the binary term)
    p_t_bin = probs_bin[torch.arange(bin_labels.size(0)), bin_labels]
    focal_weight = torch.pow(1.0 - p_t_bin, gamma)
    
    total_loss = loss_sub + beta * focal_weight * loss_bin
    return total_loss.mean()

# ---- Energy scorer (kept for checkpoint backward-compat; not used in training) ----
def compute_energy(logits, T=1.0):
    return -T * torch.logsumexp(logits / T, dim=-1)


# ---- Optimization Setup ----
def make_param_groups(model, weight_decay=0.05):
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if (
            p.ndim == 1
            or n.endswith("bias")
            or getattr(p, "_no_weight_decay", False)
            or "pos_embed" in n
        ):
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,   "weight_decay": weight_decay},
        {"params": nodecay, "weight_decay": 0.0},
    ]

EPOCHS = 1 if SMOKE else 40
WARMUP = 1 if SMOKE else 5
LR_PEAK = 3e-4
LR_MIN  = 1e-6
WEIGHT_DECAY = 0.05

optimizer = torch.optim.AdamW(make_param_groups(model, weight_decay=WEIGHT_DECAY),
                              lr=LR_PEAK, betas=(0.9, 0.999))

total_steps  = len(train_loader) * EPOCHS
warmup_steps = len(train_loader) * WARMUP
def lr_lambda(step):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return LR_MIN / LR_PEAK + 0.5 * (1 - LR_MIN / LR_PEAK) * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ep, mp in zip(self.module.parameters(), model.parameters()):
            ep.mul_(d).add_(mp.detach(), alpha=1 - d)
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            eb.copy_(mb)

ema = ModelEMA(model, decay=0.999)

# ---- Validation Threshold Calibration and Prediction Helpers ----
def calibrate_threshold(y_true_bin, p_mil):
    best_theta = 0.5
    best_f1 = -1.0
    for theta in np.arange(0.1, 0.9, 0.01):
        preds = (p_mil >= theta).astype(int)
        score = f1_score(y_true_bin, preds, average="macro")
        if score > best_f1:
            best_f1 = score
            best_theta = theta
    return best_theta, best_f1

def predict_hierarchical(probs_sub, theta):
    p_mil = probs_sub[:, 2:].sum(axis=-1)
    preds_bin = (p_mil >= theta).astype(int)
    preds_sub = np.zeros(len(probs_sub), dtype=int)
    for i in range(len(probs_sub)):
        if preds_bin[i] == 1:
            preds_sub[i] = np.argmax(probs_sub[i, 2:]) + 2
        else:
            preds_sub[i] = np.argmax(probs_sub[i, :2])
    return preds_bin, preds_sub

# ---- Training and Validation Helpers ----
AMP_CTX = (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16)) if USE_BF16 else contextlib.nullcontext

def train_one_epoch(model, loader, optimizer, scheduler, ema, epoch, total_epochs, mixup_p=0.2):
    model.train()
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs} [train]")
    n_seen, n_correct_bin, loss_sum, loss_n = 0, 0, 0.0, 0
    for step, (x, y_bin, y_sub) in enumerate(pbar):
        x = x.to(DEVICE, non_blocking=True)
        y_bin = y_bin.to(DEVICE, non_blocking=True)
        y_sub = y_sub.to(DEVICE, non_blocking=True)
        
        do_mix = (np.random.rand() < mixup_p) and (not SMOKE)
        if do_mix:
            x_in, y_soft_sub = mixup_subclass(x, y_sub, alpha=0.2, num_classes=6)
        else:
            y_soft_sub = F.one_hot(y_sub, 6).float() * 0.95 + 0.05 / 6
            x_in = x
            
        optimizer.zero_grad(set_to_none=True)
        with AMP_CTX():
            logits = model(x_in)
            loss = joint_hierarchical_loss(logits, y_soft_sub, y_bin)
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)
        
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            p_mil = probs[:, 2:].sum(dim=-1)
            preds_bin = (p_mil >= 0.5).long()
            loss_sum += loss.item() * y_bin.size(0)
            loss_n   += y_bin.size(0)
            if not do_mix:
                n_correct_bin += (preds_bin == y_bin).sum().item()
                n_seen        += y_bin.size(0)
                
        pbar.set_postfix({"loss": f"{loss.item():.4f}",
                          "acc_bin":  f"{n_correct_bin/max(1, n_seen):.3f}",
                          "lr":   f"{optimizer.param_groups[0]['lr']:.2e}"})
    return loss_sum / max(1, loss_n), n_correct_bin / max(1, n_seen)


@torch.no_grad()
def validate(model, loader, use_ema=False, tag="val", calibrated_theta=0.5):
    target_model = ema.module if use_ema else model
    target_model.eval()
    pbar = tqdm(loader, desc=f"[{tag}{' EMA' if use_ema else ''}]")
    loss_sum, n_seen = 0.0, 0
    all_probs, all_targets_bin, all_targets_sub = [], [], []
    for x, y_bin, y_sub in pbar:
        x = x.to(DEVICE, non_blocking=True)
        y_bin = y_bin.to(DEVICE, non_blocking=True)
        y_sub = y_sub.to(DEVICE, non_blocking=True)
        with AMP_CTX():
            logits = target_model(x)
            y_soft_sub = F.one_hot(y_sub, 6).float() * 0.95 + 0.05 / 6
            loss = joint_hierarchical_loss(logits, y_soft_sub, y_bin)
            
        probs = F.softmax(logits, dim=-1)
        loss_sum  += loss.item() * y_bin.size(0)
        n_seen    += y_bin.size(0)
        all_probs.append(probs.float().cpu())
        all_targets_bin.append(y_bin.cpu())
        all_targets_sub.append(y_sub.cpu())
        
    probs_all = torch.cat(all_probs).numpy()
    y_bin_all = torch.cat(all_targets_bin).numpy()
    y_sub_all = torch.cat(all_targets_sub).numpy()
    
    # Calibrate decision boundary first
    p_mil_all = probs_all[:, 2:].sum(axis=-1)
    best_theta, best_f1_bin = calibrate_threshold(y_bin_all, p_mil_all)
    
    # Predict using the specified or calibrated theta
    eval_theta = calibrated_theta if tag in ("test", "best-val") else best_theta
    preds_bin, preds_sub = predict_hierarchical(probs_all, eval_theta)
    
    acc_bin = accuracy_score(y_bin_all, preds_bin)
    acc_sub = accuracy_score(y_sub_all, preds_sub)
    bacc_bin = balanced_accuracy_score(y_bin_all, preds_bin)
    f1_bin_macro = f1_score(y_bin_all, preds_bin, average="macro")
    f1_sub_macro = f1_score(y_sub_all, preds_sub, average="macro")
    
    try: auc_bin = roc_auc_score(y_bin_all, p_mil_all)
    except: auc_bin = float("nan")
    
    return loss_sum/max(1, n_seen), acc_bin, acc_sub, bacc_bin, f1_bin_macro, f1_sub_macro, auc_bin, y_bin_all, y_sub_all, p_mil_all, probs_all, best_theta

# ---- Checkpoint Helpers ----
BEST_CKPT = os.path.join(WORK_DIR, "vimhybrid_best.pt")
LAST_CKPT = os.path.join(WORK_DIR, "vimhybrid_last.pt")

history = {"train_loss": [], "train_acc_bin": [],
           "val_loss": [], "val_acc_bin": [], "val_acc_sub": [], "val_f1_bin_macro": [], "val_f1_sub_macro": [], "val_auc": [],
           "ema_val_loss": [], "ema_val_acc_bin": [], "ema_val_acc_sub": [], "ema_val_f1_bin_macro": [], "ema_val_f1_sub_macro": [], "ema_val_auc": [],
           "lr": [], "calibrated_theta": []}


best_f1_bin_macro = -1.0
patience = 8
patience_left = patience
epoch_start = 0
if os.path.exists(LAST_CKPT):
    try:
        print(f"Loading checkpoint {LAST_CKPT} to resume training...")
        checkpoint = torch.load(LAST_CKPT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        ema.module.load_state_dict(checkpoint["ema"])
        best_f1_bin_macro = checkpoint["best_f1_bin_macro"]
        patience_left = checkpoint["patience_left"]
        history = checkpoint["history"]
        epoch_start = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {epoch_start + 1} with best F1 {best_f1_bin_macro:.4f}")
    except Exception as e:
        print(f"Failed to load checkpoint to resume, starting from scratch. Error: {e}")

# ---- Training Loop ----
print(f"Checkpoints paths:\n  {BEST_CKPT}\n  {LAST_CKPT}")
t0 = time.time()
for ep in range(epoch_start, EPOCHS):
    tl, ta_bin = train_one_epoch(model, train_loader, optimizer, scheduler, ema, ep, EPOCHS, mixup_p=(0.0 if SMOKE else 0.2))
    
    vl, va_bin, va_sub, vbacc_bin, vf1_bin, vf1_sub, vauc, _, _, _, _, v_theta = validate(model, val_loader, use_ema=False, tag="val")
    el, ea_bin, ea_sub, ebacc_bin, ef1_bin, ef1_sub, eauc, _, _, _, _, e_theta = validate(model, val_loader, use_ema=True,  tag="val")
    
    history["train_loss"].append(tl); history["train_acc_bin"].append(ta_bin)
    history["val_loss"].append(vl);   history["val_acc_bin"].append(va_bin); history["val_acc_sub"].append(va_sub)
    history["val_f1_bin_macro"].append(vf1_bin); history["val_f1_sub_macro"].append(vf1_sub); history["val_auc"].append(vauc)
    history["ema_val_loss"].append(el); history["ema_val_acc_bin"].append(ea_bin); history["ema_val_acc_sub"].append(ea_sub)
    history["ema_val_f1_bin_macro"].append(ef1_bin); history["ema_val_f1_sub_macro"].append(ef1_sub); history["ema_val_auc"].append(eauc)
    history["lr"].append(optimizer.param_groups[0]["lr"])
    history["calibrated_theta"].append(e_theta)
    
    print(f"Epoch {ep+1:02d}/{EPOCHS}  |  "
          f"train loss {tl:.4f} acc_bin {ta_bin:.3f}  |  "
          f"val loss {vl:.4f} acc_bin {va_bin:.3f} f1_sub {vf1_sub:.3f}  |  "
          f"EMA acc_bin {ea_bin:.3f} f1_sub {ef1_sub:.3f} theta {e_theta:.2f}  |  "
          f"lr {history['lr'][-1]:.2e}  |  {time.time()-t0:.1f}s")
          
    torch.save({"epoch": ep, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "ema": ema.module.state_dict(), "best_f1_bin_macro": best_f1_bin_macro,
                "patience_left": patience_left, "history": history}, LAST_CKPT)
                
    score = ef1_bin
    if score > best_f1_bin_macro:
        best_f1_bin_macro = score
        patience_left = patience
        torch.save({"epoch": ep, "model": ema.module.state_dict(),
                    "best_f1_bin_macro": best_f1_bin_macro, "history": history, 
                    "best_theta": e_theta}, BEST_CKPT)
        print(f"  -> new best (EMA F1-macro Binary {best_f1_bin_macro:.4f})")
    else:
        patience_left -= 1
        if patience_left <= 0:
            print(f"Early stopping at epoch {ep+1}")
            break

print(f"\nTraining complete in {time.time()-t0:.1f}s. Best EMA F1-macro Binary = {best_f1_bin_macro:.4f}")

# ---- Evaluation on best checkpoint ----
if __name__ == "__main__":
    print("\nEvaluating best checkpoint...")
    ck = torch.load(BEST_CKPT, weights_only=False)
    model_best = VimHybrid(num_classes=6, dim=192, d_state=32, expand=2, headdim=32, drop_path=0.0, use_mamba3=True).to(DEVICE)
    model_best.load_state_dict(ck["model"])
    model_best.eval()
    
    # 1. Calibrate theta on held-out calibration set
    print("Calibrating classification threshold theta on held-out calibration set...")
    _, _, _, _, _, _, _, y_bin_cal, y_sub_cal, p_mil_cal, probs_cal, calibrated_theta = validate(
        model_best, cal_loader, use_ema=False, tag="cal", calibrated_theta=0.5
    )
    print(f"Calibrated threshold theta: {calibrated_theta:.2f}")
    
    # 2. Extract training features for KNN-OOD
    print("\nExtracting reference training features for KNN-OOD...")
    model_best.return_features = True
    train_ds_eval = VimHybridDataset(df_tr_small if SMOKE else df_tr, IMG_DIR, out_size=IMG_SIZE, transform=val_tf)
    train_loader_eval = DataLoader(train_ds_eval, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    train_features_list = []
    train_labels_list = []
    with torch.no_grad():
        for batch_x, _, batch_y_sub in tqdm(train_loader_eval, desc="Train Features"):
            batch_x = batch_x.to(DEVICE)
            with AMP_CTX():
                feats = model_best(batch_x)
            train_features_list.append(feats.float().cpu())
            train_labels_list.append(batch_y_sub)
    train_features_all = torch.cat(train_features_list).numpy()
    train_labels_all = torch.cat(train_labels_list).numpy()
    
    # 3. Extract calibration features for KNN-OOD
    print("Extracting calibration features for KNN-OOD...")
    cal_features_list = []
    with torch.no_grad():
        for batch_x, _, batch_y_sub in tqdm(cal_loader, desc="Cal Features"):
            batch_x = batch_x.to(DEVICE)
            with AMP_CTX():
                feats = model_best(batch_x)
            cal_features_list.append(feats.float().cpu())
    cal_features_all = torch.cat(cal_features_list).numpy()
    
    # Restore model state
    model_best.return_features = False
    
    # 4. Calibrate KNN threshold on calibration set
    k_neighbors = 5
    from sklearn.neighbors import NearestNeighbors
    # L2 normalize features
    train_features_norm = train_features_all / np.maximum(np.linalg.norm(train_features_all, axis=1, keepdims=True), 1e-9)
    cal_features_norm = cal_features_all / np.maximum(np.linalg.norm(cal_features_all, axis=1, keepdims=True), 1e-9)
    
    nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm='auto').fit(train_features_norm)
    distances, _ = nbrs.kneighbors(cal_features_norm)
    knn_distances_cal = distances[:, k_neighbors - 1]
    
    calibrated_tau_knn = float(np.percentile(knn_distances_cal, 95))
    print(f"Calibrated KNN-OOD threshold tau_knn (95% TPR) on L2 normalized features: {calibrated_tau_knn:.4f}")
    
    # 5. Evaluate on validation set
    print("\nEvaluating best checkpoint on held-out validation set...")
    vl, va_bin, va_sub, vbacc_bin, vf1_bin, vf1_sub, vauc, y_bin, y_sub, p_mil, probs, _ = validate(
        model_best, val_loader, use_ema=False, tag="best-val", calibrated_theta=calibrated_theta
    )

    # 6. Overwrite best checkpoint with training feature DB, calibrated thresholds, and validation metrics
    torch.save({
        "epoch": ck.get("epoch", 39),
        "model": ck["model"],
        "best_f1_bin_macro": best_f1_bin_macro,
        "best_theta": calibrated_theta,
        "train_features": train_features_all,
        "train_labels": train_labels_all,
        "best_tau_knn": calibrated_tau_knn,
        "best_acc_bin": va_bin,
        "best_acc_sub": va_sub
    }, BEST_CKPT)
    print("Reference training features and calibrated thresholds saved to best checkpoint.")
    preds_bin, preds_sub = predict_hierarchical(probs, calibrated_theta)
    
    print(f"\n=== Best (EMA) checkpoint validation results ===")
    print(f"  Binary Accuracy          = {va_bin:.4f}")
    print(f"  Binary Balanced Accuracy = {vbacc_bin:.4f}")
    print(f"  Binary F1 (macro)        = {vf1_bin:.4f}")
    print(f"  Binary ROC AUC           = {vauc:.4f}")
    print(f"  Subclass Accuracy        = {va_sub:.4f}")
    print(f"  Subclass F1 (macro)      = {vf1_sub:.4f}")
    
    print("\nClassification report (Binary):")
    print(classification_report(y_bin, preds_bin, target_names=BINARY_NAMES, digits=4))
    
    print("\nClassification report (Subclass):")
    print(classification_report(y_sub, preds_sub, target_names=SUBCLASS_NAMES, digits=4))
    
    # Generate Heatmaps
    cm_bin = confusion_matrix(y_bin, preds_bin)
    cm_bin_norm = cm_bin.astype(np.float32) / np.maximum(1, cm_bin.sum(axis=1, keepdims=True))
    
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm_bin, annot=True, fmt="d", cmap="Blues", xticklabels=BINARY_NAMES, yticklabels=BINARY_NAMES, ax=ax[0])
    ax[0].set_title("Binary Confusion Matrix (counts)")
    sns.heatmap(cm_bin_norm, annot=True, fmt=".2%", cmap="Blues", xticklabels=BINARY_NAMES, yticklabels=BINARY_NAMES, ax=ax[1])
    ax[1].set_title("Binary Confusion Matrix (row-normalized)")
    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, "confusion_matrix_binary.png"), dpi=130)
    plt.close()
    
    cm_sub = confusion_matrix(y_sub, preds_sub)
    cm_sub_norm = cm_sub.astype(np.float32) / np.maximum(1, cm_sub.sum(axis=1, keepdims=True))
    
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    sns.heatmap(cm_sub, annot=True, fmt="d", cmap="Blues", xticklabels=SUBCLASS_NAMES, yticklabels=SUBCLASS_NAMES, ax=ax[0])
    ax[0].set_title("Subclass Confusion Matrix (counts)")
    plt.setp(ax[0].get_xticklabels(), rotation=45, ha="right")
    sns.heatmap(cm_sub_norm, annot=True, fmt=".2%", cmap="Blues", xticklabels=SUBCLASS_NAMES, yticklabels=SUBCLASS_NAMES, ax=ax[1])
    ax[1].set_title("Subclass Confusion Matrix (row-normalized)")
    plt.setp(ax[1].get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, "confusion_matrix_subclass.png"), dpi=130)
    plt.close()
    
    # Plot Curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(history["train_loss"], label="train loss", linewidth=2)
    axes[0].plot(history["val_loss"],   label="val loss",   linewidth=2)
    axes[0].plot(history["ema_val_loss"], label="EMA val loss", linestyle="--", linewidth=2)
    axes[0].set_title("Loss Curves"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history["train_acc_bin"], label="train acc binary", linewidth=2)
    axes[1].plot(history["ema_val_acc_bin"], label="EMA val acc binary", linestyle="--", linewidth=2)
    axes[1].plot(history["ema_val_acc_sub"], label="EMA val acc subclass", linestyle=":", linewidth=2)
    axes[1].set_title("Accuracy Curves"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(history["ema_val_f1_bin_macro"], label="EMA val F1 binary macro", linewidth=2)
    axes[2].plot(history["ema_val_f1_sub_macro"], label="EMA val F1 subclass macro", linestyle="--", linewidth=2)
    axes[2].set_title("F1 Metrics"); axes[2].legend(); axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, "curves.png"), dpi=130)
    plt.close()
    print("Curves and heatmaps plotted successfully.")
    
    # Write Evaluation Report to file
    report_path = os.path.join(WORK_DIR, "evaluation_report.md")
    binary_rep_str = classification_report(y_bin, preds_bin, target_names=BINARY_NAMES, digits=4)
    subclass_rep_str = classification_report(y_sub, preds_sub, target_names=SUBCLASS_NAMES, digits=4)
    
    report_content = f"""# VimHybrid Evaluation Report

## 1. Threshold Calibration
*   **Calibrated Classifier Boundary ($\\theta$)**: {calibrated_theta:.4f}
*   **Calibrated KNN-OOD Rejection Threshold ($\\tau_{{\\text{{KNN}}}}$)**: {calibrated_tau_knn:.4f}
*   **Reference Training Database**: {train_features_all.shape[0]} samples

## 2. Best Checkpoint Validation Metrics
*   **Binary Accuracy**          = {va_bin:.4f}
*   **Binary Balanced Accuracy** = {vbacc_bin:.4f}
*   **Binary F1 (macro)**        = {vf1_bin:.4f}
*   **Binary ROC AUC**           = {vauc:.4f}
*   **Subclass Accuracy**        = {va_sub:.4f}
*   **Subclass F1 (macro)**      = {vf1_sub:.4f}

## 3. Classification Reports

### Binary Classification
```
{binary_rep_str}
```

### Subclass Classification
```
{subclass_rep_str}
```
"""
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Evaluation report written successfully to {report_path}")


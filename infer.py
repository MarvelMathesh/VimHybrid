import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import os, sys, math, time
from collections import OrderedDict

try:
    from mamba_ssm.modules.mamba_simple import Mamba
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    pass

try:
    from mamba_ssm import Mamba3
    MAMBA3_OK = True
except ImportError:
    MAMBA3_OK = False

class _RefSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, headdim=32, **kw):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, bias=True, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, u):
        B, L, D = u.shape
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :L]
        x = x.transpose(1, 2)
        x = F.silu(x)
        y = x
        y = y * F.silu(z)
        return self.out_proj(y)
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
            nn.Conv2d(out_c, max(1, out_c // se_r), 1, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(1, out_c // se_r), out_c, 1, 1, 0),
            nn.Sigmoid(),
        ) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        out = self.proj(self.conv(x))
        out = out * self.se(out)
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
        
        x_rope = self.rope2d(x, H, W)
        x_norm = self.norm(x_rope)
        
        if self.scan_type == "horizontal":
            y_fwd = self.mamba_fwd(x_norm)
            y_bwd = self.mamba_bwd(x_norm.flip(1)).flip(1)
            fused = y_fwd + y_bwd
        elif self.scan_type == "vertical":
            x_2d = x_norm.view(B, H, W, D).transpose(1, 2).reshape(B, L, D)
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
).to(device)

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
    dummy = torch.randn(2, 3, 224, 224, device=device)
    out = model(dummy)
    print(f"Dry forward OK -> logits shape {tuple(out.shape)}")

def compute_energy(logits, T=1.0):
    # E(x) = -T * logsumexp(logits / T, dim=-1)
    return -T * torch.logsumexp(logits / T, dim=-1)

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
IMG_SIZE = 224
RESIZE   = 255

_preproc = A.Compose([
    A.LongestMaxSize(max_size=RESIZE),
    A.PadIfNeeded(min_height=RESIZE, min_width=RESIZE, border_mode=0, fill=0),
    A.CenterCrop(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ToTensorV2(),
])

CLASS_NAMES = ["civilian", "military"]
SUBCLASS_NAMES = ["civilian car", "civilian aircraft", "military truck", "military tank", "military aircraft", "military helicopter"]

def load_and_preprocess(paths):
    origs = []
    for p in paths:
        arr = np.asarray(Image.open(p).convert("RGB"))
        origs.append(_preproc(image=arr)["image"])
    return torch.stack(origs)

def compute_knn_distance(query_feats, train_feats, k=5):
    # L2 normalize query and train features
    q_norm = query_feats / np.maximum(np.linalg.norm(query_feats, axis=1, keepdims=True), 1e-9)
    t_norm = train_feats / np.maximum(np.linalg.norm(train_feats, axis=1, keepdims=True), 1e-9)
    
    q_sq = np.sum(q_norm**2, axis=1, keepdims=True)
    t_sq = np.sum(t_norm**2, axis=1)
    dists_sq = q_sq + t_sq - 2 * np.dot(q_norm, t_norm.T)
    dists = np.sqrt(np.maximum(dists_sq, 0.0))
    dists_sorted = np.sort(dists, axis=1)
    idx = min(k - 1, train_feats.shape[0] - 1)
    return dists_sorted[:, idx]

def build_model(ckpt_path, device):
    print(f"[load] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    model = VimHybrid(num_classes=6)
    
    # Check for DDP prefixes
    if any(k.startswith('module.') for k in sd.keys()):
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
    
    model.load_state_dict(sd, strict=True)
    n = sum(p.numel() for p in model.parameters())
    print(f"[load] params: {n/1e6:.3f} M")
    
    best_f1 = ckpt.get('best_f1m_bin', float('nan'))
    calibrated_theta = ckpt.get('best_theta', 0.5)
    
    # KNN-OOD database features & threshold
    train_features = ckpt.get("train_features", None)
    train_labels = ckpt.get("train_labels", None)
    best_tau_knn = ckpt.get("best_tau_knn", None)
    
    # Legacy fallbacks
    calibrated_tau_e = ckpt.get('best_tau_e', None)
    
    print(f"[load] best EMA F1-macro binary at save: {best_f1:.4f}")
    print(f"[load] calibrated threshold theta at save: {calibrated_theta:.2f}")
    if train_features is not None:
        print(f"[load] KNN-OOD reference database loaded: {train_features.shape[0]} samples")
        print(f"[load] calibrated KNN threshold tau_knn: {best_tau_knn:.4f}")
    else:
        print(f"[load] WARNING: No KNN-OOD database found in checkpoint.")
        if calibrated_tau_e is not None:
            print(f"[load] Fallback energy threshold tau_e at save: {calibrated_tau_e:.4f}")
            
    return model.to(device).eval(), calibrated_theta, train_features, train_labels, best_tau_knn, calibrated_tau_e

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: infer.py <images...>")
        sys.exit(1)
    
    paths = sys.argv[1:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = "./vimhybrid_runs/vimhybrid_best.pt"
    
    model, theta, train_features, train_labels, tau_knn, tau_e = build_model(ckpt_path, device)
    
    x = load_and_preprocess(paths).to(device)
    
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        # 1. Get classification logits
        logits_all = model(x)
        
        # 2. Get pooled features for KNN-OOD
        model.return_features = True
        feats_all = model(x)
        model.return_features = False
        
        # Move everything to CPU / float32 / numpy
        logits_all_cpu = logits_all.float().cpu()
        feats_all_cpu = feats_all.float().cpu().numpy()
        
        logits_mil = logits_all_cpu[:, 2:]
        logits_civ = logits_all_cpu[:, :2]
        
        # logsumexp over subclasses for binary probability
        lse_mil = torch.logsumexp(logits_mil, dim=-1)
        lse_civ = torch.logsumexp(logits_civ, dim=-1)
        # binary prob
        p_mil = torch.sigmoid(lse_mil - lse_civ)
        
        probs_all = F.softmax(logits_all_cpu, dim=-1).numpy()
        p_mil = p_mil.numpy()
        
        # Legacy energy calculation
        energies = compute_energy(logits_all_cpu).numpy()
        
    # Perform KNN-OOD distance computation if features are loaded
    knn_distances = None
    if train_features is not None and tau_knn is not None:
        knn_distances = compute_knn_distance(feats_all_cpu, train_features, k=5)
    
    dt = (time.perf_counter() - t0) * 1000
    
    print()
    for i, p in enumerate(paths):
        fname = os.path.basename(p)
        pm = p_mil[i]
        
        # Check OOD status
        is_ood = False
        if knn_distances is not None:
            dist = knn_distances[i]
            if dist > tau_knn:
                print(f"  REJECT -> unknown/OOD            reason=knn                                  distance={dist:7.4f} (threshold={tau_knn:7.4f})  | {fname}")
                is_ood = True
        elif tau_e is not None:
            eng = energies[i]
            if eng > tau_e:
                print(f"  REJECT -> unknown/OOD            reason=energy                               energy={eng:7.4f} (threshold={tau_e:7.4f})  | {fname}")
                is_ood = True
                
        if is_ood:
            continue
            
        is_mil = pm >= theta
        if is_mil:
            sub_idx = 2 + np.argmax(probs_all[i, 2:])
            sub_name = SUBCLASS_NAMES[sub_idx]
            cls_str = "MIL -> " + sub_name
            color = "\033[91m"
        else:
            sub_idx = np.argmax(probs_all[i, :2])
            sub_name = SUBCLASS_NAMES[sub_idx]
            cls_str = "CIV -> " + sub_name
            color = "\033[92m"
            
        # Optional print distance info if available
        dist_info = f"  dist={knn_distances[i]:7.4f}" if knn_distances is not None else f"  energy={energies[i]:7.4f}"
        print(f"{color}{cls_str:<25}\033[0m P(mil)={pm:.4f}{dist_info}  | {fname}")
        
    print(f"\n{len(paths)} image(s) in {dt:.0f} ms")

if __name__ == '__main__':
    main()

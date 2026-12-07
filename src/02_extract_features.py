"""02_extract_features.py

Feature extraction for the four model tiers plus per-image runtime instrumentation.

Features
--------
M1 : 24-d  RGB + HSV channel statistics (mean, sd, Q25, Q75)
M2 : 36-d  M1 + center-vs-outer mean difference and relative contrast
           (center = central 50% x 50% box; eps = 1e-4)
M4a: 2048-d frozen torchvision ResNet50 penultimate feature
M4b: 768-d  frozen torchvision ViT-B/16 penultimate feature

All caches go to cache/ which is git-ignored.

Runtime
-------
Per image, batch size 1, 10 warm-up passes, time.perf_counter(), with
torch.cuda.synchronize() around every GPU forward. Results are written to
outputs/ddi/predictions/per_image_runtime.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "ddi_data"
IMG_DIR = DATA_DIR / "Files_files"
CACHE = ROOT / "cache"
PRED_DIR = ROOT / "outputs" / "ddi" / "predictions"
CACHE.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-4
WARMUP = 10
SEED = 42

CHANNELS = ["R", "G", "B", "H", "S", "V"]


# --------------------------------------------------------------------------- #
# hand-crafted features
# --------------------------------------------------------------------------- #
def rgb_to_hsv_float(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB->HSV. Input (H,W,3) in [0,1]; H in degrees [0,360), S,V in [0,1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    nonzero = diff > 1e-12
    # where max is r
    mr = nonzero & (mx == r)
    h[mr] = (60.0 * ((g[mr] - b[mr]) / diff[mr])) % 360.0
    # where max is g
    mg = nonzero & (mx == g) & ~mr
    h[mg] = 60.0 * ((b[mg] - r[mg]) / diff[mg]) + 120.0
    # where max is b
    mb = nonzero & (mx == b) & ~mr & ~mg
    h[mb] = 60.0 * ((r[mb] - g[mb]) / diff[mb]) + 240.0
    s = np.where(mx > 1e-12, diff / np.maximum(mx, 1e-12), 0.0)
    v = mx
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def channel_stats(stack: np.ndarray) -> np.ndarray:
    """stack: (H,W,6). Returns 24-d: mean, sd, Q25, Q75 per channel."""
    flat = stack.reshape(-1, stack.shape[-1])
    out = np.empty(stack.shape[-1] * 4, dtype=np.float32)
    out[0::4] = flat.mean(axis=0)
    out[1::4] = flat.std(axis=0)
    out[2::4] = np.percentile(flat, 25, axis=0)
    out[3::4] = np.percentile(flat, 75, axis=0)
    return out


def contrast_features(stack: np.ndarray) -> np.ndarray:
    """Center (50%x50%) vs outer means; returns 12-d (6 diff + 6 relative)."""
    h, w, c = stack.shape
    r0, r1 = int(round(0.25 * h)), int(round(0.75 * h))
    c0, c1 = int(round(0.25 * w)), int(round(0.75 * w))
    center = stack[r0:r1, c0:c1, :].reshape(-1, c)
    outer = np.concatenate(
        [
            stack[:r0, :, :].reshape(-1, c),
            stack[r1:, :, :].reshape(-1, c),
            stack[r0:r1, :c0, :].reshape(-1, c),
            stack[r0:r1, c1:, :].reshape(-1, c),
        ],
        axis=0,
    )
    mu_c = center.mean(axis=0)
    mu_o = outer.mean(axis=0)
    diff = mu_c - mu_o
    rel = diff / (np.abs(mu_o) + EPS)
    return np.concatenate([diff, rel]).astype(np.float32)


def m1_names() -> list[str]:
    return [f"{ch}_{s}" for s in ("mean", "sd", "q25", "q75") for ch in CHANNELS]


def m2_names() -> list[str]:
    return m1_names() + [f"{ch}_{s}" for s in ("center_minus_outer", "rel_contrast") for ch in CHANNELS]


# --------------------------------------------------------------------------- #
# deep backbones
# --------------------------------------------------------------------------- #
class FrozenBackbone:
    """Frozen ImageNet backbone returning penultimate 2-D features."""

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        if name == "resnet50":
            net = resnet50(weights=ResNet50_Weights.DEFAULT)
            net.fc = torch.nn.Identity()
            self.dim = 2048
        elif name == "vit_b_16":
            net = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
            net.heads = torch.nn.Identity()
            self.dim = 768
        else:
            raise ValueError(name)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net.to(device)

    def preprocess(self) -> transforms.Compose:
        return transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    @torch.no_grad()
    def forward_batch(self, batch: torch.Tensor) -> np.ndarray:
        batch = batch.to(self.device, non_blocking=False)
        feats = self.net(batch)
        return feats.detach().float().cpu().numpy()


def main() -> int:
    t_start = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print("STEP 02  FEATURE EXTRACTION")
    print("=" * 78)
    print(f"device : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    md = pd.read_csv(DATA_DIR / "ddi_metadata.csv")
    md["malignant"] = md["malignant"].astype(str).str.lower().isin(["true", "1", "yes"])
    md["skin_tone"] = md["skin_tone"].astype(int)
    n = len(md)
    print(f"images : {n}")

    m1 = np.zeros((n, 24), dtype=np.float32)
    m2 = np.zeros((n, 36), dtype=np.float32)
    widths = np.zeros(n, dtype=int)
    heights = np.zeros(n, dtype=int)

    t_load = np.zeros(n)
    t_hsv = np.zeros(n)
    t_m1 = np.zeros(n)
    t_m2 = np.zeros(n)

    resnet = FrozenBackbone("resnet50", device)
    vit = FrozenBackbone("vit_b_16", device)
    res_tf, vit_tf = resnet.preprocess(), vit.preprocess()
    print(f"backbones : ResNet50 dim={resnet.dim}, ViT-B/16 dim={vit.dim}")

    # warm-up so that the first timed image is not penalised by lazy init
    warm_img = Image.open(IMG_DIR / md.loc[0, "DDI_file"]).convert("RGB")
    for _ in range(WARMUP):
        for bb, tf in ((resnet, res_tf), (vit, vit_tf)):
            x = tf(warm_img).unsqueeze(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            bb.forward_batch(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
    print(f"warm-up   : {WARMUP} passes per backbone")

    t_res_pre = np.zeros(n)
    t_res_fwd = np.zeros(n)
    t_vit_pre = np.zeros(n)
    t_vit_fwd = np.zeros(n)

    print("\n-- pass 1/2: hand-crafted features + per-image timing --")
    for i, row in enumerate(md.itertuples(index=False)):
        p = IMG_DIR / row.DDI_file
        t0 = time.perf_counter()
        with Image.open(p) as im:
            rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        widths[i], heights[i] = rgb_u8.shape[1], rgb_u8.shape[0]
        rgb = rgb_u8.astype(np.float32) / 255.0
        t1 = time.perf_counter()
        hsv = rgb_to_hsv_float(rgb)
        t2 = time.perf_counter()
        stack = np.concatenate([rgb, hsv], axis=-1)
        m1[i] = channel_stats(stack)
        t3 = time.perf_counter()
        m2[i, :24] = m1[i]
        m2[i, 24:] = contrast_features(stack)
        t4 = time.perf_counter()

        t_load[i] = (t1 - t0) * 1e3
        t_hsv[i] = (t2 - t1) * 1e3
        t_m1[i] = (t3 - t2) * 1e3
        t_m2[i] = (t4 - t3) * 1e3

        if (i + 1) % 200 == 0:
            print(f"   {i+1}/{n}")

    # sanity: hand-crafted features finite
    for nm, arr in (("M1", m1), ("M2", m2)):
        assert np.isfinite(arr).all(), f"{nm} contains non-finite values"
        print(f"  {nm}: shape={arr.shape} finite=ok "
              f"min={arr.min():.4g} max={arr.max():.4g}")

    print("\n-- pass 2/2: frozen deep features + per-image timing --")
    res_feat = np.zeros((n, resnet.dim), dtype=np.float32)
    vit_feat = np.zeros((n, vit.dim), dtype=np.float32)
    for i, row in enumerate(md.itertuples(index=False)):
        p = IMG_DIR / row.DDI_file
        with Image.open(p) as im:
            img = im.convert("RGB")

        t0 = time.perf_counter()
        xr = res_tf(img).unsqueeze(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        res_feat[i] = resnet.forward_batch(xr)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        t3 = time.perf_counter()
        xv = vit_tf(img).unsqueeze(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t4 = time.perf_counter()
        vit_feat[i] = vit.forward_batch(xv)[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t5 = time.perf_counter()

        t_res_pre[i] = (t1 - t0) * 1e3
        t_res_fwd[i] = (t2 - t1) * 1e3
        t_vit_pre[i] = (t4 - t3) * 1e3
        t_vit_fwd[i] = (t5 - t4) * 1e3

        if (i + 1) % 200 == 0:
            print(f"   {i+1}/{n}")

    for nm, arr in (("ResNet50", res_feat), ("ViT-B/16", vit_feat)):
        assert np.isfinite(arr).all(), f"{nm} contains non-finite values"
        print(f"  {nm}: shape={arr.shape} finite=ok "
              f"mean|f|={np.abs(arr).mean():.4f} sd={arr.std():.4f}")

    # ------------------------------------------------------------------ save
    print("\n-- caching --")
    np.save(CACHE / "m1_features.npy", m1)
    np.save(CACHE / "m2_features.npy", m2)
    np.save(CACHE / "resnet50_features.npy", res_feat)
    np.save(CACHE / "vit_b16_features.npy", vit_feat)
    md[["DDI_ID", "DDI_file", "skin_tone", "malignant"]].to_csv(
        CACHE / "feature_ids.csv", index=False, encoding="utf-8"
    )
    with open(CACHE / "feature_names.txt", "w", encoding="utf-8") as f:
        f.write("M1\n" + "\n".join(m1_names()) + "\n\nM2\n" + "\n".join(m2_names()) + "\n")

    runtime = pd.DataFrame(
        {
            "DDI_ID": md["DDI_ID"].values,
            "DDI_file": md["DDI_file"].values,
            "skin_tone": md["skin_tone"].values,
            "malignant": md["malignant"].values,
            "width": widths,
            "height": heights,
            "t_load_ms": t_load,
            "t_hsv_ms": t_hsv,
            "m1_extract_ms": t_m1,
            "m2_extract_ms": t_m2,
            "resnet_pre_ms": t_res_pre,
            "resnet_forward_ms": t_res_fwd,
            "vit_pre_ms": t_vit_pre,
            "vit_forward_ms": t_vit_fwd,
        }
    )
    runtime.to_csv(PRED_DIR / "per_image_runtime.csv", index=False, encoding="utf-8")

    print("\n-- per-image timing summary (ms) --")
    for col in [
        "t_load_ms",
        "t_hsv_ms",
        "m1_extract_ms",
        "m2_extract_ms",
        "resnet_pre_ms",
        "resnet_forward_ms",
        "vit_pre_ms",
        "vit_forward_ms",
    ]:
        v = runtime[col].values
        print(f"  {col:<18} median={np.median(v):7.3f}  IQR=[{np.percentile(v,25):6.3f}, "
              f"{np.percentile(v,75):7.3f}]  max={v.max():8.3f}")

    print(f"\nwritten: {CACHE}")
    print(f"written: {PRED_DIR / 'per_image_runtime.csv'}")
    print(f"total wall time: {time.perf_counter() - t_start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

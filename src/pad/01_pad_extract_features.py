"""01_pad_extract_features.py

Feature extraction and per-image runtime instrumentation for PAD-UFES-20
(1546 locked analysis images), reusing the exact feature definitions and
frozen backbones from src/02_extract_features.py for cross-dataset comparability.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
PAD_CACHE = ROOT / "cache" / "padufes"
IMG_DIR = PAD_CACHE / "images"
FEAT_DIR = PAD_CACHE / "features"
PRED_DIR = ROOT / "outputs" / "pad" / "predictions"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
WARMUP = 10


def load_ddi_extractor():
    spec = importlib.util.spec_from_file_location(
        "_ddi_extract_ref", ROOT / "src" / "02_extract_features.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    t_start = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    ext = load_ddi_extractor()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 78)
    print("PAD STEP 01  FEATURE EXTRACTION (1546 LOCKED IMAGES)")
    print("=" * 78)
    print(f"device : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    df = pd.read_csv(PAD_CACHE / "final_locked_analysis.csv", keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["in_age_analysis"] = df["in_age_analysis"].astype(str) == "True"
    n = len(df)
    assert n == 1546, f"Expected 1546 rows, got {n}"
    print(f"images : {n} (lesions={df['lesion_key'].nunique()}, patients={df['patient_id'].nunique()})")

    m1 = np.zeros((n, 24), dtype=np.float32)
    m2 = np.zeros((n, 36), dtype=np.float32)
    widths = np.zeros(n, dtype=int)
    heights = np.zeros(n, dtype=int)

    t_load = np.zeros(n)
    t_hsv = np.zeros(n)
    t_m1 = np.zeros(n)
    t_m2 = np.zeros(n)

    resnet = ext.FrozenBackbone("resnet50", device)
    vit = ext.FrozenBackbone("vit_b_16", device)
    res_tf, vit_tf = resnet.preprocess(), vit.preprocess()
    print(f"backbones : ResNet50 dim={resnet.dim}, ViT-B/16 dim={vit.dim}")

    warm_img = Image.open(IMG_DIR / df.loc[0, "img_id"]).convert("RGB")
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
    for i, row in enumerate(df.itertuples(index=False)):
        p = IMG_DIR / row.img_id
        t0 = time.perf_counter()
        with Image.open(p) as im:
            rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        widths[i], heights[i] = rgb_u8.shape[1], rgb_u8.shape[0]
        rgb = rgb_u8.astype(np.float32) / 255.0
        t1 = time.perf_counter()
        hsv = ext.rgb_to_hsv_float(rgb)
        t2 = time.perf_counter()
        stack = np.concatenate([rgb, hsv], axis=-1)
        m1[i] = ext.channel_stats(stack)
        t3 = time.perf_counter()
        m2[i, :24] = m1[i]
        m2[i, 24:] = ext.contrast_features(stack)
        t4 = time.perf_counter()

        t_load[i] = (t1 - t0) * 1e3
        t_hsv[i] = (t2 - t1) * 1e3
        t_m1[i] = (t3 - t2) * 1e3
        t_m2[i] = (t4 - t3) * 1e3

        if (i + 1) % 400 == 0:
            print(f"   {i+1}/{n}")

    for nm, arr in (("M1", m1), ("M2", m2)):
        assert np.isfinite(arr).all(), f"{nm} contains non-finite values"
        print(f"  {nm}: shape={arr.shape} finite=ok min={arr.min():.4g} max={arr.max():.4g}")

    print("\n-- pass 2/2: frozen deep features + per-image timing --")
    res_feat = np.zeros((n, resnet.dim), dtype=np.float32)
    vit_feat = np.zeros((n, vit.dim), dtype=np.float32)
    for i, row in enumerate(df.itertuples(index=False)):
        p = IMG_DIR / row.img_id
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

        if (i + 1) % 400 == 0:
            print(f"   {i+1}/{n}")

    for nm, arr in (("ResNet50", res_feat), ("ViT-B/16", vit_feat)):
        assert np.isfinite(arr).all(), f"{nm} contains non-finite values"
        print(f"  {nm}: shape={arr.shape} finite=ok mean|f|={np.abs(arr).mean():.4f} sd={arr.std():.4f}")

    np.save(FEAT_DIR / "m1_features.npy", m1)
    np.save(FEAT_DIR / "m2_features.npy", m2)
    np.save(FEAT_DIR / "resnet50_features.npy", res_feat)
    np.save(FEAT_DIR / "vit_b16_features.npy", vit_feat)

    df[["img_id", "patient_id", "lesion_key", "label", "age_group",
        "in_age_analysis", "outer_fold", "inner_fold"]].to_csv(
        FEAT_DIR / "feature_index.csv", index=False, encoding="utf-8"
    )

    runtime = pd.DataFrame({
        "img_id": df["img_id"].values,
        "patient_id": df["patient_id"].values,
        "lesion_key": df["lesion_key"].values,
        "age_group": df["age_group"].values,
        "in_age_analysis": df["in_age_analysis"].values,
        "label": df["label"].values,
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
    })
    runtime.to_csv(PRED_DIR / "pad_per_image_runtime.csv", index=False, encoding="utf-8")

    print("\n-- per-image timing summary (ms) --")
    for col in [
        "t_load_ms", "t_hsv_ms", "m1_extract_ms", "m2_extract_ms",
        "resnet_pre_ms", "resnet_forward_ms", "vit_pre_ms", "vit_forward_ms"
    ]:
        v = runtime[col].values
        print(f"  {col:<18} median={np.median(v):7.3f}  IQR=[{np.percentile(v,25):6.3f}, "
              f"{np.percentile(v,75):7.3f}]  max={v.max():8.3f}")

    print(f"\nwritten: {FEAT_DIR}")
    print(f"written: {PRED_DIR / 'pad_per_image_runtime.csv'}")
    print(f"total wall time: {time.perf_counter() - t_start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared color descriptors and frozen ImageNet feature extraction for both cohorts."""
from __future__ import annotations

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

EPS = 1e-4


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
    out[2::4], out[3::4] = np.percentile(flat, (25, 75), axis=0)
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


class FrozenBackbone:
    """Frozen ImageNet backbone returning penultimate 2-D features."""

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device
        if name == "resnet50":
            net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            net.fc = torch.nn.Identity()
            self.dim = 2048
        elif name == "vit_b_16":
            net = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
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


def extract_images(open_image, names, destination):
    """Decode once. Both backbones use exactly the same 224-pixel input tensor."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(names)
    print(f"{n} images on {device}")
    nets = {name: FrozenBackbone(name, device) for name in ("resnet50", "vit_b_16")}
    transform = nets["resnet50"].preprocess()
    arrays = {tag: np.empty((n, dim), dtype=np.float32) for tag, dim in (
        ("m1", 24), ("m2", 36), ("resnet50", nets["resnet50"].dim), ("vit_b16", nets["vit_b_16"].dim))}
    for i, name in enumerate(names):
        with open_image(name) as stream, Image.open(stream) as source:
            image = source.convert("RGB")
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        stack = np.concatenate([rgb, rgb_to_hsv_float(rgb)], axis=-1)
        arrays["m1"][i] = channel_stats(stack)
        arrays["m2"][i, :24] = arrays["m1"][i]
        arrays["m2"][i, 24:] = contrast_features(stack)
        del stack, rgb
        tensor = transform(image).unsqueeze(0).to(device)
        arrays["resnet50"][i] = nets["resnet50"].forward_batch(tensor)[0]
        arrays["vit_b16"][i] = nets["vit_b_16"].forward_batch(tensor)[0]
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    for tag, values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite features in {tag}")
        np.save(destination / f"{tag}_features.npy", values)

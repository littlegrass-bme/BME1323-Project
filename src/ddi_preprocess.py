"""Deterministic DDI preprocessing shared by the sample sheet and experiment."""
import cv2
import numpy as np

# ---- fixed operator parameters (locked before any experiment) ----
P1_PARAMS = {
    "border_detect_threshold": 30,   # mean RGB below this counts as dark border
    "border_strip_px": 3,            # how thick a strip to test at each edge
    "min_border_frac": 0.02,         # only inpaint if a border covers >2%
    "line_min_length_frac": 0.35,    # a line must span 35% of the short side
    "line_dilate_px": 5,             # widen detected lines before inpainting
    # A lesion is judged against the skin around it, so the crop must keep a
    # generous ring of normal skin. A first attempt with margin 0.35 and padding
    # 0.18 shrank the median image to 53% of its area (5th percentile 5%), which
    # would have amputated most of that reference ring. These values keep the
    # median crop close to the full frame.
    "min_leak_margin": 1.20,         # ring width as a multiple of the lesion size
    "crop_padding_frac": 0.55,       # extra padding around the lesion box
    "crop_max_area_frac": 0.92,      # skip nearly full-frame crops
    "crop_min_area_frac": 0.18,      # reject crops with too little context
    "min_crop_side_px": 96,          # sanity floor on crop size
}
P2_PARAMS = {
    "clip_percentile": (1.0, 99.0),  # luminance stretch limits
    "max_scale": 1.35,               # cap the amplification to stay "mild"
}


def lesion_box(img: np.ndarray) -> tuple[int, int, int, int, float]:
    """Bounding box of the most unusual region (PROXY, not a segmentation)."""
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(grey, (0, 0), 15)
    diff = cv2.absdiff(grey, blur).astype(np.float32)
    diff /= (diff.max() + 1e-6)
    m = (diff > 0.25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return 0, 0, w, h, 0.0
    areas = st[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    x, y = int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP])
    bw, bh = int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT])
    frac = float(areas[k - 1] / (h * w))
    return x, y, bw, bh, frac


def apply_p1(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Artifact removal plus a lesion-centred crop that keeps surrounding skin."""
    h, w = img.shape[:2]
    out = img.copy()
    info = {"inpainted_border": False, "inpainted_lines": 0, "cropped": False,
            "crop_box": [0, 0, w, h]}

    # ---- 1. dark borders ----
    # Test each edge INDEPENDENTLY. Averaging a whole edge first would hide a
    # dark band whenever the rest of that edge is bright skin, which is exactly
    # the common case here: the earlier version of this code used the edge mean
    # and consequently removed no border at all.
    strip = P1_PARAMS["border_strip_px"]
    thr = P1_PARAMS["border_detect_threshold"]
    mask = np.zeros((h, w), np.uint8)
    for sl in (np.s_[:strip, :], np.s_[-strip:, :], np.s_[:, :strip], np.s_[:, -strip:]):
        band = out[sl].reshape(-1, 3)
        if float((band.mean(axis=1) < thr).mean()) > 0.5:
            mask[sl] = 255
    if mask.mean() / 255 > P1_PARAMS["min_border_frac"]:
        out = cv2.inpaint(out, mask, 3, cv2.INPAINT_TELEA)
        info["inpainted_border"] = True

    # ---- 2. long straight lines (rulers, lash marks, pointers) ----
    grey = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 50, 150)
    min_len = int(P1_PARAMS["line_min_length_frac"] * min(h, w))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=min_len, maxLineGap=6)
    if lines is not None:
        lm = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(lm, (x1, y1), (x2, y2), 255, P1_PARAMS["line_dilate_px"])
        # a line thinner than ~0.6% of the frame is an annotation, not anatomy
        if 0 < lm.mean() / 255 < 0.006:
            out = cv2.inpaint(out, lm, 3, cv2.INPAINT_TELEA)
            info["inpainted_lines"] = int(len(lines))

    # ---- 3. crop around the unusual region, keeping surrounding skin ----
    x, y, bw, bh, frac = lesion_box(out)
    if 0.0 < frac < 0.40:
        # the ring of normal skin must stay: pad generously in every direction
        pad = int(max(bw, bh) * P1_PARAMS["crop_padding_frac"])
        ring = int(max(bw, bh) * P1_PARAMS["min_leak_margin"])
        x0 = max(0, x - pad - ring // 2)
        y0 = max(0, y - pad - ring // 2)
        x1 = min(w, x + bw + pad + ring // 2)
        y1 = min(h, y + bh + pad + ring // 2)
        area_frac = ((x1 - x0) * (y1 - y0)) / (w * h)
        big_enough = (area_frac <= P1_PARAMS["crop_max_area_frac"]
                      and area_frac >= P1_PARAMS["crop_min_area_frac"])
        if (x1 - x0) >= P1_PARAMS["min_crop_side_px"] and \
                (y1 - y0) >= P1_PARAMS["min_crop_side_px"] and big_enough:
            out = out[y0:y1, x0:x1]
            info["cropped"] = True
            info["crop_box"] = [int(x0), int(y0), int(x1), int(y1)]
    info["lesion_proxy_frac"] = round(frac, 4)
    return out, info


def apply_p2(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(L, P2_PARAMS["clip_percentile"])
    if hi - lo < 1e-6:
        return img
    scale = min(255.0 / (hi - lo), P2_PARAMS["max_scale"])
    L2 = np.clip((L - lo) * scale + lo, 0, 255)
    L2 = np.clip(L2 - L2.mean() + L.mean(), 0, 255)
    lab[..., 0] = L2.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

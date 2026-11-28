"""P3: border-referenced Lab/HSV pseudo-label generator."""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects

def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < 1e-5:
        scale = float(np.std(x))
    if scale < 1e-5:
        scale = 1.0
    return np.clip((x - med) / scale, -4.0, 4.0)

def border_ring_mask(height: int, width: int, ratio: float = 0.08) -> np.ndarray:
    t = max(2, int(round(min(height, width) * ratio)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:t, :] = True
    mask[-t:, :] = True
    mask[:, :t] = True
    mask[:, -t:] = True
    return mask

def make_pseudo_label(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Returns:
      hard: uint8 {0,255}
      soft: uint8 [0,255], continuous confidence map
      info: diagnostic values
    """
    h, w = rgb.shape[:2]
    image01 = rgb.astype(np.float32) / 255.0

    lab = rgb2lab(image01).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv_s = hsv[:, :, 1] / 255.0
    hsv_v = hsv[:, :, 2] / 255.0

    border = border_ring_mask(h, w)
    # Estimate surrounding skin/background from image-border pixels only.
    bg_lab = np.median(lab[border], axis=0)
    bg_s = float(np.median(hsv_s[border]))
    bg_v = float(np.median(hsv_v[border]))

    # Cue 1: lesion darkness relative to border reference (Lab L).
    darkness = np.maximum(bg_lab[0] - lab[:, :, 0], 0.0)

    # Cue 2: color distance from border reference in perceptual Lab space.
    lab_delta = lab - bg_lab.reshape(1, 1, 3)
    color_distance = np.sqrt(np.sum(lab_delta * lab_delta, axis=2))

    # Cue 3: saturation and value deviations from the surrounding skin.
    saturation_difference = np.abs(hsv_s - bg_s)
    value_difference = np.maximum(bg_v - hsv_v, 0.0)

    # Robust normalization makes cues less sensitive to absolute image scale.
    score = (
        0.42 * robust_z(darkness)
        + 0.38 * robust_z(color_distance)
        + 0.12 * robust_z(saturation_difference)
        + 0.08 * robust_z(value_difference)
    ).astype(np.float32)

    # Light spatial smoothing reduces isolated pixel noise without requiring GT.
    score = cv2.GaussianBlur(score, (5, 5), sigmaX=0.8, sigmaY=0.8)

    try:
        threshold = float(threshold_otsu(score))
    except Exception:
        threshold = float(np.median(score))

    candidate = score >= threshold
    area_ratio = float(candidate.mean())

    # Avoid degenerate Otsu outcomes on unusually uniform images.
    if area_ratio < 0.005 or area_ratio > 0.75:
        threshold = float(np.percentile(score, 75))
        candidate = score >= threshold

    min_area = max(12, int(0.0015 * h * w))
    hole_area = max(20, int(0.002 * h * w))

    candidate = remove_small_objects(
        candidate.astype(bool), max_size=max(0, min_area - 1)
    )
    candidate = remove_small_holes(
        candidate.astype(bool), max_size=max(0, hole_area - 1)
    )

    # Mild closing to fill tiny gaps in the lesion candidate.
    candidate_u8 = candidate.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate_u8 = cv2.morphologyEx(
        candidate_u8, cv2.MORPH_CLOSE, kernel, iterations=1
    )

    # Select one plausible component, but do not force a component if none is large enough.
    n_labels, component_map, stats, _ = cv2.connectedComponentsWithStats(
        (candidate_u8 > 0).astype(np.uint8), connectivity=8
    )
    if n_labels > 1:
        best_label = None
        best_rank = -1e9
        for label_id in range(1, n_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            component = component_map == label_id
            component_score = float(np.mean(score[component]))
            touches_border = bool(
                np.any(component[0, :]) or np.any(component[-1, :])
                or np.any(component[:, 0]) or np.any(component[:, -1])
            )
            rank = component_score + 0.10 * np.log1p(area)
            if touches_border:
                rank -= 0.45
            if rank > best_rank:
                best_rank = rank
                best_label = label_id

        if best_label is not None:
            candidate_u8 = (component_map == best_label).astype(np.uint8) * 255

    hard = candidate_u8.astype(np.uint8)

    # Continuous soft target: sigmoid of the color score around the Otsu threshold.
    # This is a relative confidence map, not a calibrated lesion probability.
    spread = max(float(np.std(score)) * 0.35, 0.15)
    logits = np.clip((score - threshold) / spread, -12.0, 12.0)
    probability = 1.0 / (1.0 + np.exp(-logits))
    probability = cv2.GaussianBlur(
        probability.astype(np.float32), (5, 5), sigmaX=0.8, sigmaY=0.8
    )
    soft = np.clip(probability * 255.0, 0, 255).astype(np.uint8)

    info = {
        "threshold": threshold,
        "hard_area_ratio": float((hard > 0).mean()),
        "soft_mean": float(soft.mean() / 255.0),
    }
    return hard, soft, info

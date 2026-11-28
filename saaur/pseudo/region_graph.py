"""P4: local Python SLED-inspired region-graph implementation.

This implementation uses color propagation over SLIC regions. It is not a
line-for-line port of official Java structural-entropy merging.
"""
import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu
from skimage.segmentation import slic
from skimage.morphology import remove_small_holes, remove_small_objects

def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < eps:
        scale = float(np.std(x))
    if scale < eps:
        scale = 1.0
    return np.clip((x - med) / scale, -4.0, 4.0)

def build_region_adjacency(labels: np.ndarray, n_regions: int):
    """Build undirected adjacency and boundary-contact counts from SLIC labels."""
    pairs = []
    # Horizontal neighboring superpixels
    a = labels[:, :-1]
    b = labels[:, 1:]
    m = a != b
    if np.any(m):
        pairs.append(np.stack([a[m], b[m]], axis=1))
    # Vertical neighboring superpixels
    a = labels[:-1, :]
    b = labels[1:, :]
    m = a != b
    if np.any(m):
        pairs.append(np.stack([a[m], b[m]], axis=1))

    if not pairs:
        return []

    pair_arr = np.concatenate(pairs, axis=0)
    pair_arr.sort(axis=1)
    pair_arr = pair_arr[(pair_arr[:, 0] != pair_arr[:, 1])]
    if pair_arr.size == 0:
        return []

    unique_pairs, counts = np.unique(pair_arr, axis=0, return_counts=True)
    return [(int(u), int(v), int(c)) for (u, v), c in zip(unique_pairs, counts)]

def python_region_graph_mask(
    rgb: np.ndarray,
    n_segments: int = 400,
    compactness: float = 10.0,
) -> np.ndarray:
    """
    Produce a binary lesion-like mask using:
      1) SLIC superpixels,
      2) superpixel Lab/color statistics,
      3) image-border regions as an unsupervised skin/background reference,
      4) edge-aware region-graph score propagation,
      5) thresholding and connected-component cleanup.

    This is intentionally a lightweight no-Java fallback, not an exact SLED port.
    """
    h, w = rgb.shape[:2]
    image01 = rgb.astype(np.float32) / 255.0
    lab = rgb2lab(image01).astype(np.float32)

    labels = slic(
        image01,
        n_segments=max(50, int(n_segments)),
        compactness=float(compactness),
        start_label=0,
        convert2lab=True,
        enforce_connectivity=True,
        channel_axis=-1,
    ).astype(np.int32)

    region_ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    n_regions = len(region_ids)
    if n_regions < 2:
        return np.zeros((h, w), dtype=np.uint8)

    # np.unique() preserves the 2-D shape of its inverse map for 2-D labels.
    # np.bincount() requires 1-D indices and weights, so flatten both in the
    # same row-major order before computing per-superpixel means.
    inverse_flat = inverse.reshape(-1).astype(np.int64, copy=False)
    flat_lab = lab.reshape(-1, 3)
    counts = counts.astype(np.float64, copy=False)
    means = np.zeros((n_regions, 3), dtype=np.float32)
    for c in range(3):
        channel_sum = np.bincount(
            inverse_flat, weights=flat_lab[:, c].astype(np.float64, copy=False),
            minlength=n_regions
        )
        means[:, c] = (channel_sum / np.maximum(counts, 1.0)).astype(np.float32)

    # A superpixel is a border region if it touches the outermost image rows/columns.
    border_ids = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ]))
    border_mask = np.isin(region_ids, border_ids)
    if not np.any(border_mask):
        border_mask[:] = True

    # Robust border reference approximates surrounding skin without using GT.
    border_lab = means[border_mask]
    bg_ref = np.median(border_lab, axis=0)

    delta = means - bg_ref[None, :]
    delta_e = np.sqrt(np.sum(delta * delta, axis=1))
    # Lesions are often darker than surrounding skin; this is a cue, not a hard rule.
    darkness = bg_ref[0] - means[:, 0]
    chroma_diff = np.sqrt(
        (means[:, 1] - bg_ref[1]) ** 2 + (means[:, 2] - bg_ref[2]) ** 2
    )

    # Superpixel centroids for a weak centre prior; do not make it dominant.
    yy, xx = np.indices((h, w))
    # Use the flattened inverse map here as well; inverse itself is 2-D.
    x_sum = np.bincount(
        inverse_flat, weights=xx.reshape(-1).astype(np.float64, copy=False),
        minlength=n_regions
    )
    y_sum = np.bincount(
        inverse_flat, weights=yy.reshape(-1).astype(np.float64, copy=False),
        minlength=n_regions
    )
    cx = x_sum / np.maximum(counts, 1.0)
    cy = y_sum / np.maximum(counts, 1.0)
    dist = np.sqrt(((cx - (w - 1) / 2) / max(w / 2, 1)) ** 2 +
                   ((cy - (h - 1) / 2) / max(h / 2, 1)) ** 2)
    centrality = 1.0 - np.clip(dist / np.sqrt(2), 0, 1)

    score = (
        0.48 * robust_z(delta_e)
        + 0.30 * robust_z(darkness)
        + 0.14 * robust_z(chroma_diff)
        + 0.08 * robust_z(centrality)
    )

    # Region-graph propagation: adjacent regions with similar Lab colors exchange
    # more score; this encourages local consistency without using any labels.
    edges = build_region_adjacency(labels, n_regions)
    if edges:
        lab_scale = float(np.median(delta_e) + 1e-3)
        accum = np.zeros(n_regions, dtype=np.float64)
        weight_sum = np.zeros(n_regions, dtype=np.float64)
        for u, v, boundary_len in edges:
            color_dist = float(np.linalg.norm(means[u] - means[v]))
            weight = np.exp(-color_dist / max(lab_scale, 1e-3)) * min(boundary_len, 20)
            accum[u] += weight * score[v]
            accum[v] += weight * score[u]
            weight_sum[u] += weight
            weight_sum[v] += weight
        neighbor_mean = np.divide(
            accum, weight_sum, out=score.astype(np.float64).copy(),
            where=weight_sum > 0
        )
        score = (0.72 * score + 0.28 * neighbor_mean).astype(np.float32)

    # Border-touching regions are more likely background. Penalize, but do not
    # forcibly exclude them because lesions may touch the image border.
    score[border_mask] -= 0.18

    if not np.isfinite(score).all() or float(np.std(score)) < 1e-6:
        # Conservative fallback: Otsu on Lab L-channel, polarity chosen by border.
        l_channel = lab[:, :, 0]
        threshold = threshold_otsu(l_channel)
        border_l = float(np.median(np.concatenate([
            l_channel[0, :], l_channel[-1, :], l_channel[:, 0], l_channel[:, -1]
        ])))
        lesion_is_dark = float(np.mean(l_channel < threshold)) < 0.5 and border_l >= threshold
        mask = l_channel < threshold if lesion_is_dark else l_channel > threshold
        return (mask.astype(np.uint8) * 255)

    try:
        threshold = float(threshold_otsu(score))
    except Exception:
        threshold = float(np.median(score))
    region_foreground = score >= threshold
    mask = region_foreground[labels]

    # Morphological cleanup at 224x224 scale.
    min_pixels = max(12, int(0.0015 * h * w))
    hole_threshold = max(20, int(0.002 * h * w))

    # scikit-image >= 0.26 replaces min_size/area_threshold with max_size.
    # Subtract one to preserve the old strict "smaller than threshold" behavior.
    mask = remove_small_objects(mask.astype(bool), max_size=max(0, min_pixels - 1))
    mask = remove_small_holes(mask, max_size=max(0, hole_threshold - 1))

    mask_u8 = (mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Keep the strongest nontrivial connected component; avoid returning all image.
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), connectivity=8
    )
    if count > 1:
        best_idx = None
        best_score = -1e9
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_pixels:
                continue
            comp = components == idx
            comp_labels = labels[comp]
            comp_region_ids = np.unique(comp_labels)
            comp_score = float(np.mean(score[comp_region_ids]))
            touches_border = bool(
                np.any(comp[0, :]) or np.any(comp[-1, :]) or
                np.any(comp[:, 0]) or np.any(comp[:, -1])
            )
            # Prefer coherent, high-score components; mildly penalize border contact.
            rank = comp_score + 0.15 * np.log1p(area) - (0.8 if touches_border else 0.0)
            if rank > best_score:
                best_score = rank
                best_idx = idx
        if best_idx is not None:
            mask_u8 = (components == best_idx).astype(np.uint8) * 255

    # Guard against degenerate masks. Keep the computed result, but log the area.
    return mask_u8

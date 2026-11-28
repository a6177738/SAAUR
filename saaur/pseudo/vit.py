"""P1/P2: three-cluster DINO/MoCoV3 feature pseudo-labels."""
import os
import cv2
import numpy as np
import torch
from torchvision import transforms
from sklearn.cluster import KMeans

IMAGE_SIZE = 224
RANDOM_STATE = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint

def strip_prefix(key, prefixes):
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
                break
    return key


def l2_normalize_features(feature_map):
    """Input [1,C,H,W], normalize each spatial feature vector along C."""
    arr = feature_map[0].permute(1, 2, 0).detach().cpu().numpy()
    norms = np.linalg.norm(arr, axis=2, keepdims=True)
    arr = arr / np.maximum(norms, 1e-8)
    return arr.astype(np.float32)

def cluster_feature_map(feature_map, k):
    """
    Returns:
      probs: [k,H,W] soft membership probabilities
      labels: [H,W] integer KMeans labels
      counts: per-cluster pixel counts
    Soft assignments use distance-squared logits with a common temperature
    rule. This is a heuristic soft membership, not a calibrated probability.
    """
    matrix_3d = l2_normalize_features(feature_map)
    h, w, c = matrix_3d.shape
    matrix = matrix_3d.reshape(-1, c)

    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(matrix)
    distances = km.transform(matrix).astype(np.float32)

    scale = max(float(np.median(distances)), 1e-8)
    temperature = 0.15
    logits = -(distances ** 2) / (2.0 * (temperature * scale) ** 2 + 1e-8)
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(np.clip(logits, -60.0, 0.0))
    probs = exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-8)
    probs = probs.T.reshape(k, h, w).astype(np.float32)
    return probs, labels.reshape(h, w), np.bincount(labels, minlength=k).tolist()

def resize_soft(mask):
    return cv2.resize(
        mask.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )


def select_foreground_cluster(probs):
    """
    Choose a cluster without GT using a weak center/area prior.
    This is the training-target selection heuristic; it can fail when
    lesions are eccentric or when the center is not lesion tissue.
    """
    k, h, w = probs.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    max_dist = np.sqrt(cx * cx + cy * cy) + 1e-8
    center_weight = np.exp(
        -((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (0.32 * max(h, w)) ** 2)
    )

    scores = []
    for cid in range(k):
        mask = probs[cid] >= 0.5
        area = float(mask.mean())
        if area <= 0.005 or area >= 0.95:
            scores.append(-1e6)
            continue
        center_fraction = float((mask * center_weight).sum() / (mask.sum() + 1e-8))
        # Prefer a reasonably sized, centrally located cluster; weakly penalize
        # extremely large regions. This is not a learned or GT-informed rule.
        area_penalty = abs(np.log(max(area, 1e-6) / 0.35))
        scores.append(center_fraction - 0.08 * area_penalty)
    return int(np.argmax(scores))

def largest_component(mask):
    binary = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (labels == best).astype(np.uint8)

def load_mocov3_vit(path):
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError("Install timm first: pip install timm") from exc

    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = extract_state_dict(checkpoint)
    prefixes = (
        "module.base_encoder.", "base_encoder.",
        "module.encoder_q.", "encoder_q.", "module.", "base_encoder."
    )
    target = model.state_dict()
    compatible = {}
    for key, value in state.items():
        new_key = strip_prefix(key, prefixes)
        if new_key in target and target[new_key].shape == value.shape:
            compatible[new_key] = value

    required = ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight", "blocks.0.mlp.fc1.weight", "norm.weight")
    missing = [key for key in required if key not in compatible]
    if missing:
        raise RuntimeError(
            "MoCoV3 ViT checkpoint does not match this timm model. "
            f"Required tensors missing: {missing}. Do not proceed with random weights."
        )
    loaded_blocks = sum(key.startswith("blocks.") for key in compatible)
    if loaded_blocks < 100:
        raise RuntimeError(f"Too few ViT block tensors loaded: {loaded_blocks}")
    incompatible = model.load_state_dict(compatible, strict=False)
    backbone_missing = [k for k in incompatible.missing_keys if not k.startswith("head.")]
    if backbone_missing:
        raise RuntimeError(f"Incomplete MoCoV3 backbone: {backbone_missing}")
    print("MoCoV3 ViT loaded tensors:", len(compatible), "| loaded block tensors:", loaded_blocks)
    print("MoCoV3 ViT missing keys:", incompatible.missing_keys[:20])
    return model.eval().to(DEVICE)


def read_rgb_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return norm(tensor).unsqueeze(0).to(DEVICE)

def load_dino(path, repo="facebookresearch/dino:main"):
    DINO_CKPT = str(path)
    DINO_REPO = repo
    if not os.path.isfile(DINO_CKPT):
        raise FileNotFoundError("DINO checkpoint not found: " + DINO_CKPT)
    # Use cached official DINO model code but never download pretrained weights.
    source = "local" if os.path.isdir(DINO_REPO) else "github"
    model = torch.hub.load(DINO_REPO, "dino_vitb8", pretrained=False, source=source)
    checkpoint = torch.load(DINO_CKPT, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("teacher"), dict):
        state = checkpoint["teacher"]
    else:
        state = checkpoint
    prefixes = ("module.", "backbone.", "student.", "teacher.")
    cleaned = {}
    for key, value in state.items():
        cleaned[strip_prefix(key, prefixes)] = value
    target = model.state_dict()
    compatible = {
        key: value for key, value in cleaned.items()
        if key in target and target[key].shape == value.shape
    }
    required = ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight", "blocks.0.mlp.fc1.weight", "norm.weight")
    missing = [key for key in required if key not in compatible]
    if missing:
        raise RuntimeError("DINO checkpoint mismatch; required tensors missing: " + repr(missing))
    incompatible = model.load_state_dict(compatible, strict=False)
    missing_backbone = [
        key for key in incompatible.missing_keys
        if key.startswith(("patch_embed.", "blocks.", "norm."))
    ]
    if missing_backbone:
        raise RuntimeError("DINO backbone incomplete: " + repr(missing_backbone[:20]))
    print("DINO loaded tensors:", len(compatible))
    print("DINO missing keys:", incompatible.missing_keys[:20])
    return model.eval().to(DEVICE)

def extract_timm_vit_features(model, image_tensor):
    with torch.no_grad():
        x = model.patch_embed(image_tensor)
        if hasattr(model, "_pos_embed"):
            x = model._pos_embed(x)
        else:
            cls = model.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls, x), dim=1) + model.pos_embed
            x = model.pos_drop(x)
        if hasattr(model, "patch_drop"):
            x = model.patch_drop(x)
        if hasattr(model, "norm_pre"):
            x = model.norm_pre(x)
        for block in model.blocks:
            x = block(x)
        if hasattr(model, "norm"):
            x = model.norm(x)
        tokens = x[:, 1:, :]
    n = int(tokens.shape[1] ** 0.5)
    if n * n != tokens.shape[1]:
        raise RuntimeError("Unexpected MoCoV3 ViT patch token count: " + str(tokens.shape[1]))
    return tokens.transpose(1, 2).reshape(1, tokens.shape[-1], n, n)

def extract_dino_features(model, image_tensor):
    with torch.no_grad():
        tokens = model.get_intermediate_layers(image_tensor, n=1)[0]
        tokens = tokens[:, 1:, :]
    n = int(tokens.shape[1] ** 0.5)
    if n * n != tokens.shape[1]:
        raise RuntimeError("Unexpected DINO patch token count: " + str(tokens.shape[1]))
    return tokens.transpose(1, 2).reshape(1, tokens.shape[-1], n, n)

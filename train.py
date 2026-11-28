"""SAAUR core training, adapted from RPI_C0_C5_ISIC2018_train.py.

Default: C0 baseline and C5 SAAUR, sharing the exact E5 training state.
C1--C4 remain available as the original core coefficient controls.
Only training images and pseudo-labels enter coefficient calibration.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from saaur.loss import RPIAdaptiveCLoss

try:
    from saaur.model import RPIResUNet34
except Exception as exc:
    raise ImportError("Cannot import saaur.model.RPIResUNet34") from exc

DATA_ROOT = Path("data/ISIC2018")
SOURCES = ("P1", "P2", "P3", "P4")
SOURCE_ALIASES = {
    "P1": "P1", "P1_DINO": "P1", "P1_DINO_ViTB8": "P1",
    "P2": "P2", "P2_MoCoV3": "P2", "P2_MoCoV3_ViTB16": "P2",
    "P3": "P3", "P3_Traditional": "P3", "P6": "P3", "P6_Traditional": "P3",
    "P4": "P4", "P4_SLED": "P4", "P7": "P4", "P7_SLED": "P4",
}
ABLATIONS = ("C0", "C1", "C2", "C3", "C4", "C5")
RISK_MODES = ("C2", "C3", "C4", "C5")
SOURCE_MODES = ("C5",)
C4_LAMBDA_GLOBAL = 4.0
C5_LAMBDA_GLOBAL = 4.0
ABLATION_DESC = {
    "C0": "fixed scalar c=0.5 for E1-E30",
    "C1": "median BCE calibration from shared C0-E5 checkpoint",
    "C2": "mean uncertainty-risk T calibration from shared C0-E5 checkpoint",
    "C3": "P90 uncertainty-risk T calibration from shared C0-E5 checkpoint",
    "C4": "global Top-10% T calibration",
    "C5": "corrected global-to-source Top-10% T calibration",
}



def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def capture_rng_state():
    """Capture CPU/CUDA and Python/NumPy RNG states on CPU for safe serialization."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        # Keep CUDA RNG tensors on CPU: set_rng_state_all expects CPU ByteTensors.
        "torch_cuda": [state.cpu() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])


def load_data_module(year):
    from saaur.data import configured_module
    return configured_module(DATA_ROOT), Path("saaur/data.py")


def normalize_image_key(value):
    """Normalize image names consistently across CSV, Dataset and DataLoader."""
    stem = Path(str(value)).stem.lower()
    endings = (
        "_unique_soft", "_unique_hard", "_ground_truth", "_groundtruth",
        "_segmentation", "_prediction", "_probability", "_p7_sled",
        "_sled_mask", "_soft", "_hard", "_pseudo", "_mask", "_label",
        "_p7", "_p6", "_gt",
    )
    changed = True
    while changed:
        changed = False
        for ending in endings:
            if stem.endswith(ending):
                stem = stem[:-len(ending)]
                changed = True
                break
    return stem


def load_structural_q(csv_path, year, image_names, q_column="auto"):
    """Read precomputed image/source structural scores with normalized keys.

    Accepted score columns:
      - Q: preferred explicit column name;
      - R: supported alias for the region-structure proxy exported by
           exp1_anchor_quality.py (that script writes R and D, not Q).

    Keys are normalized image stems, never Path objects or filenames with
    extensions, so they match DataLoader batch['name'] robustly.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Structural score CSV not found: {csv_path}")

    table = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        required = {"image", "source"}
        if not required.issubset(fields):
            raise ValueError(
                f"{csv_path} must contain columns image and source; "
                f"got {reader.fieldnames}"
            )

        if q_column == "auto":
            selected_q_col = "Q" if "Q" in fields else ("R" if "R" in fields else None)
        else:
            selected_q_col = q_column
        if selected_q_col is None or selected_q_col not in fields:
            raise ValueError(
                f"Cannot find structural quality column. Requested={q_column}; "
                f"available columns={reader.fieldnames}. Expected Q, or R "
                f"if using exp1_anchor_quality.py output."
            )

        for row in reader:
            ds = (row.get("dataset") or "").strip()
            if ds and str(year) not in ds:
                continue

            source_raw = (row.get("source") or "").strip()
            source = SOURCE_ALIASES.get(source_raw)
            if source is None:
                raise ValueError(f"Unrecognized source in score CSV: {source_raw!r}")

            image_key = normalize_image_key(row["image"])
            key = (image_key, source)
            if key in table:
                raise ValueError(f"Duplicate structural score row: {key}")

            value = float(row[selected_q_col])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{selected_q_col} must be finite and in [0,1], "
                    f"got {value} for {key}"
                )
            table[key] = value

    cache = {}
    missing = []
    for image_path in image_names:
        image_key = normalize_image_key(image_path)
        values = []
        for source in SOURCES:
            key = (image_key, source)
            if key not in table:
                missing.append((str(image_path), source, image_key))
            else:
                values.append(table[key])
        if len(values) == 4:
            # Store by normalized string key, not by Path object.
            cache[image_key] = np.asarray(values, dtype=np.float32)

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} image/source structural scores. "
            f"Examples: {missing[:12]}"
        )
    if len(cache) != len(image_names):
        raise RuntimeError(
            f"Structural score matching mismatch: {len(cache)} scores for "
            f"{len(image_names)} training images. Check duplicate image stems."
        )
    return cache


def metric(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    eps = 1e-7
    return {
        "dice": float((2 * tp + eps) / (2 * tp + fp + fn + eps)),
        "iou": float((tp + eps) / (tp + fp + fn + eps)),
        "sensitivity": float((tp + eps) / (tp + fn + eps)),
        "specificity": float((tn + eps) / (tn + fp + eps)),
        "accuracy": float((tp + tn + eps) / (tp + tn + fp + fn + eps)),
        "fp": int(fp), "fn": int(fn),
    }


def select_component(mask, centrality_weight=0.35, centrality_sigma=0.65):
    binary = np.ascontiguousarray(mask.astype(np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 2:
        return binary
    h, w = binary.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half_diag = max(np.hypot(cx, cy), 1e-8)
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    dist = np.hypot(centers[1:, 0] - cx, centers[1:, 1] - cy) / half_diag
    centrality = np.exp(-0.5 * (dist / centrality_sigma) ** 2)
    score = (areas / max(areas.max(), 1.0)) * (
        (1.0 - centrality_weight) + centrality_weight * centrality
    )
    return (labels == 1 + int(np.argmax(score))).astype(np.uint8)


def append_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def tail_statistic(values, mode):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Nonfinite/empty risk vector")
    if mode == "C2":
        return float(values.mean()), "mean", len(values)
    if mode == "C3":
        return float(np.quantile(values, 0.90)), "P90", 0
    if mode in ("C4", "C5"):
        k = max(1, int(np.ceil(0.10 * len(values))))
        return float(np.partition(values, len(values) - k)[-k:].mean()), "Top10", k
    raise ValueError(f"Unsupported tail-statistic mode: {mode}")


def make_calibration_from_arrays(mode, names, t_source, v, q_source, bce_source, args):
    """
    Calibration from the common C0-E5 checkpoint.
    T_ij = mean_p(1-exp(-sigma_ij(p))).
    T_i = Q-weighted aggregation of the four source-specific T_ij.
    C5 = corrected global anchor + source-relative adjustment.
    """
    t_source = np.asarray(t_source, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    q_source = np.asarray(q_source, dtype=np.float64)
    bce_source = np.asarray(bce_source, dtype=np.float64)
    n = len(names)
    if t_source.shape != (n, 4) or q_source.shape != (n, 4):
        raise ValueError("T/Q arrays must have shape [N,4]")
    if bce_source.shape != (n, 4) or v.shape != (n,):
        raise ValueError("BCE/V arrays have inconsistent shapes")
    if not all(np.isfinite(x).all() for x in (t_source, v, q_source, bce_source)):
        raise ValueError("Nonfinite calibration data")
    if np.any((q_source < 0) | (q_source > 1)):
        raise ValueError("Q must be in [0,1]")

    eps = float(args.scale_eps)
    q_mean = q_source.mean(axis=0)
    q_global = float(q_mean.mean())
    t_global = (q_source * t_source).sum(axis=1) / np.maximum(q_source.sum(axis=1), eps)

    c_global = None
    lambda_used = None
    source_s = None
    source_u = None
    source_d = None
    source_c_unclipped = None
    n_selected = 0

    if mode == "C1":
        raw_stat = float(np.median(bce_source))
        c_scalar = float(np.clip(raw_stat, args.c_min, args.c_max))
        c = np.full(4, c_scalar, dtype=np.float64)
        stat_name = "median_BCE"
        stat_values = {s: raw_stat for s in SOURCES}

    elif mode in ("C2", "C3", "C4"):
        stat, stat_name, n_selected = tail_statistic(t_global, mode)
        lambda_used = C4_LAMBDA_GLOBAL
        c_global = float(np.clip(
            args.c_ref * np.exp(lambda_used * (q_global * stat - args.s_ref)),
            args.c_min, args.c_max
        ))
        c = np.full(4, c_global, dtype=np.float64)
        stat_values = {s: stat for s in SOURCES}

    elif mode == "C5":
        # Corrected C5: global reference first, then source-relative adjustment.
        global_stat, global_stat_name, n_selected = tail_statistic(t_global, "C5")
        lambda_used = C5_LAMBDA_GLOBAL  # dataset-specific lambda
        c_global = float(np.clip(
            args.c_ref * np.exp(lambda_used * (q_global * global_stat - args.s_ref)),
            args.c_min, args.c_max
        ))

        source_s = np.asarray([
            tail_statistic(t_source[:, j], "C5")[0] for j in range(4)
        ], dtype=np.float64)
        source_u = q_mean * source_s
        log_u = np.log(source_u + eps)
        source_d = log_u - log_u.mean()
        source_c_unclipped = c_global * np.exp(args.beta_source * source_d)
        c = np.clip(source_c_unclipped, args.c_min, args.c_max)
        stat_name = "source_T_Top10"
        stat_values = dict(zip(SOURCES, map(float, source_s)))

    else:
        raise ValueError(f"Unknown ablation mode: {mode}")

    metadata = {
        "mode": mode,
        "description": ABLATION_DESC[mode],
        "dataset": "ISIC2018",
        "n_train_images": int(n),
        "source_order": list(SOURCES),
        "Q_source_mean": dict(zip(SOURCES, map(float, q_mean))),
        "Q_global": q_global,
        "T_source_mean": dict(zip(SOURCES, map(float, t_source.mean(axis=0)))),
        "T_global_mean": float(t_global.mean()),
        "BCE_source_mean": dict(zip(SOURCES, map(float, bce_source.mean(axis=0)))),
        "statistic": stat_name,
        "statistic_values": stat_values,
        "n_selected_global_top10": int(n_selected),
        "lambda_global_used": lambda_used,
        "c_global": c_global,
        "c_final": dict(zip(SOURCES, map(float, c))),
        "c_granularity": "source" if mode == "C5" else "global",
        "c_ref": float(args.c_ref),
        "s_ref": float(args.s_ref),
        "beta_source": float(args.beta_source) if mode == "C5" else None,
        "c_min": float(args.c_min),
        "c_max": float(args.c_max),
        "source_S_Top10": dict(zip(SOURCES, map(float, source_s))) if source_s is not None else None,
        "source_u": dict(zip(SOURCES, map(float, source_u))) if source_u is not None else None,
        "source_d": dict(zip(SOURCES, map(float, source_d))) if source_d is not None else None,
        "source_c_before_clip": dict(zip(SOURCES, map(float, source_c_unclipped))) if source_c_unclipped is not None else None,
        "GT_used_for_calibration": False,
        "calibration_checkpoint": "shared C0 E5 checkpoint",
        "global_mapping_formula": "clip(c_ref * exp(lambda_global * (Q_global * S_global - s_ref)), c_min, c_max)",
        "source_mapping_formula": "clip(c_global * exp(beta_source * (log(Qbar_j*S_j+eps) - mean_k(log(Qbar_k*S_k+eps)))), c_min, c_max)" if mode == "C5" else None,
    }

    rows = []
    for i, name in enumerate(names):
        row = {
            "image": name,
            "T_global": float(t_global[i]),
            "V_disagreement": float(v[i]),
            "BCE_mean": float(bce_source[i].mean()),
        }
        for j, source in enumerate(SOURCES):
            row[f"Q_{source}"] = float(q_source[i, j])
            row[f"T_{source}"] = float(t_source[i, j])
            row[f"BCE_{source}"] = float(bce_source[i, j])
        rows.append(row)
    return c, metadata, rows


@torch.no_grad()
def calibrate(mode, model, loader, q_cache, device, args, outdir, year):
    model.eval()
    names=[]; t_src_rows=[]; v_rows=[]; q_rows=[]; bce_rows=[]
    for batch in tqdm(loader,desc=f'[ISIC{year} {mode}] calibration TRAIN only'):
        image=batch['image'].to(device,non_blocking=True)
        pseudo=batch['pseudo'].to(device,non_blocking=True).float()
        output=model(image,pseudo)
        sigma=torch.nn.functional.softplus(output['uncertainty_raw'].float()).clamp(max=args.max_sigma)
        atten=(1-torch.exp(-sigma)).mean(dim=(2,3)).cpu().numpy()
        logits=output['logits'].float().expand_as(pseudo)
        bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,pseudo.clamp(0,1),reduction='none').mean(dim=(2,3)).cpu().numpy()
        v=(4*pseudo.clamp(0,1).var(dim=1,unbiased=False).mean(dim=(1,2))).cpu().numpy()
        for i,name in enumerate(batch['name']):
            key=normalize_image_key(name)
            if mode in RISK_MODES:
                if key not in q_cache: raise KeyError(f'Missing structural quality for {name}')
                q=q_cache[key]
            else:
                q=np.ones(4,dtype=np.float32)
            names.append(name); t_src_rows.append(atten[i]); v_rows.append(v[i]); q_rows.append(q); bce_rows.append(bce[i])
    if not names: raise RuntimeError('Empty calibration dataset')
    c,meta,rows=make_calibration_from_arrays(mode,names,np.asarray(t_src_rows),np.asarray(v_rows),np.asarray(q_rows),np.asarray(bce_rows),args)
    meta.update(dataset=f'ISIC{year}',n_train_images=len(names),warmup_epochs=args.warmup_epochs)
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/'calibration.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    with (outdir/'calibration_per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f'[CALIBRATION] ISIC{year} {mode}: '+str(meta['c_final']),flush=True)
    return (c if mode in SOURCE_MODES else float(c[0])),meta


@torch.no_grad()
def evaluate(model, loader, device, epoch, outdir, args):
    model.eval()
    per_image = []
    for batch in tqdm(loader, desc=f"[EVAL] epoch {epoch}", leave=False):
        image = batch["image"].to(device, non_blocking=True)
        gt = batch["gt"].detach().cpu().numpy()[:, 0] >= 0.5
        output = model(image)
        prob = torch.sigmoid(output["logits"].float())[:, 0].cpu().numpy()
        for i, name in enumerate(batch["name"]):
            for threshold in args.thresholds:
                pred = (prob[i] >= threshold).astype(np.uint8)
                if args.component_filter:
                    pred = select_component(pred, args.centrality_weight, args.centrality_sigma)
                per_image.append({
                    "epoch": epoch, "image": name, "threshold": threshold,
                    **metric(pred, gt[i]),
                })

    summary = []
    for threshold in args.thresholds:
        subset = [r for r in per_image if r["threshold"] == threshold]
        row = {"epoch": epoch, "threshold": threshold, "n_images": len(subset)}
        for key in ("dice", "iou", "sensitivity", "specificity", "accuracy", "fp", "fn"):
            values = np.asarray([r[key] for r in subset], dtype=np.float64)
            row[key + "_mean"] = float(values.mean())
            row[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)

    logs = outdir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    per_fields = list(per_image[0]) if per_image else []
    if per_fields:
        append_rows(logs / "epoch_test_per_image.csv", per_image, per_fields)
    sum_fields = list(summary[0]) if summary else []
    if sum_fields:
        append_rows(logs / "epoch_test_metrics.csv", summary, sum_fields)
    for row in summary:
        print(
            f"[EVAL] E{epoch:03d} t={row['threshold']:.2f} "
            f"Dice={row['dice_mean']:.5f} IoU={row['iou_mean']:.5f} "
            f"SEN={row['sensitivity_mean']:.5f} SPE={row['specificity_mean']:.5f}",
            flush=True,
        )


def train_one(year, mode, args, device):
    seed_all(args.seed)
    data_mod, data_path = load_data_module(year)
    train_ds = data_mod.FourSourceISIC(split="train", augment=True)
    calib_ds = data_mod.FourSourceISIC(split="train", augment=False)
    test_ds = data_mod.FourSourceISIC(split="test", augment=False)

    q_csv = args.quality_csv
    if mode in RISK_MODES:
        if q_csv is not None:
            q_cache = load_structural_q(q_csv, year, calib_ds.images, q_column="Q")
        else:
            from saaur.data import structural_quality
            q_cache = {}
            quality_generator = torch.Generator().manual_seed(args.seed + 4001)
            for batch in DataLoader(calib_ds, batch_size=1, shuffle=False, generator=quality_generator):
                p = batch["pseudo"][0].numpy()
                regions = batch["region"][0].numpy()
                q_cache[normalize_image_key(batch["name"][0])] = np.array([
                    structural_quality(x, regions) for x in p], dtype=np.float32)
    else:
        q_cache = None

    outdir = args.output / f"ISIC{year}" / mode / f"seed_{args.seed}"
    if outdir.exists():
        raise FileExistsError(f"Output directory already exists: {outdir}; choose another --output")
    (outdir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (outdir / "logs").mkdir(parents=True, exist_ok=True)

    config = {
        **vars(args), "dataset": f"ISIC{year}", "mode": mode,
        "description": ABLATION_DESC[mode], "seed": args.seed,
        "data_module": str(data_path), "model": "RPIResUNet34",
        "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
        "python": sys.version, "platform": platform.platform(),
        "device": str(device), "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "alpha_policy": "original RPI alpha, unchanged",
         "c_policy": "C0 fixed scalar; C1-C4 global scalar; C5 corrected global-anchor + source-relative coefficients",
        "lambda_global_C4": C4_LAMBDA_GLOBAL,
        "lambda_global_C5": C5_LAMBDA_GLOBAL,
        "structural_score_column": "Q",
        "V_definition": "fixed from four pseudo-label sources, no GT",
        "training_policy": "C0 trained E1-E30; C1-C5 load the exact C0 E5 checkpoint and branch at E6",
        "shared_warmup_checkpoint": str(args.output / f"ISIC{year}" / "C0" / f"seed_{args.seed}" / "checkpoints" / "shared_warmup_E5.pth"),
    }
    (outdir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    model = RPIResUNet34(pretrained=(args.pretrained if mode == "C0" else False), attention_size=args.attention_size).to(device)
    criterion = RPIAdaptiveCLoss(
        alpha_min=args.alpha_min, alpha_max=args.alpha_max, max_sigma=args.max_sigma
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    common = dict(batch_size=args.batch_size, num_workers=args.workers,
                  pin_memory=(device.type == "cuda"), drop_last=False)
    # Dedicated generators isolate data-order randomness from model/dropout RNG.
    train_generator = torch.Generator(device="cpu")
    train_generator.manual_seed(args.seed + 1001)
    calib_generator = torch.Generator(device="cpu")
    calib_generator.manual_seed(args.seed + 2001)
    test_generator = torch.Generator(device="cpu")
    test_generator.manual_seed(args.seed + 3001)
    train_loader = DataLoader(train_ds, shuffle=True, generator=train_generator, **common)
    calib_loader = DataLoader(calib_ds, shuffle=False, generator=calib_generator, **common)
    test_loader = DataLoader(test_ds, shuffle=False, generator=test_generator, **common)

    shared_warmup_path = (args.output / f"ISIC{year}" / "C0" / f"seed_{args.seed}"
                          / "checkpoints" / "shared_warmup_E5.pth")
    start_epoch = 1 if mode == "C0" else args.warmup_epochs + 1
    shared_state = None
    if mode != "C0":
        if not shared_warmup_path.is_file():
            raise FileNotFoundError(
                f"Shared C0 E{args.warmup_epochs} checkpoint not found: {shared_warmup_path}. "
                "Run C0 first (the script does this automatically when started with the normal mode list)."
            )
        # map_location=cpu is intentional: CUDA RNG states must remain CPU ByteTensors.
        shared_state = torch.load(shared_warmup_path, map_location="cpu", weights_only=False)
        if (shared_state["epoch"] != args.warmup_epochs
                or shared_state["seed"] != args.seed
                or shared_state["dataset"] != f"ISIC{year}"):
            raise ValueError("Shared warm-up checkpoint epoch, seed or dataset does not match this run")
        if shared_state["scheduler"]["T_max"] != args.epochs:
            raise ValueError("Use the same --epochs as C0 to preserve the shared cosine schedule")
        model.load_state_dict(shared_state["model"], strict=True)
        optimizer.load_state_dict(shared_state["optimizer"])
        scheduler.load_state_dict(shared_state["scheduler"])
        scaler.load_state_dict(shared_state["scaler"])
        train_generator.set_state(shared_state["train_loader_generator_state"].cpu())
        print(
            f"[SHARED E5] ISIC{year} {mode}: loaded C0 E{args.warmup_epochs} model/optimizer/scheduler/scaler "
            f"from {shared_warmup_path}; branch starts at E{start_epoch}",
            flush=True,
        )
        (outdir / "warmup_reference.json").write_text(
            json.dumps({
                "source_mode": "C0", "source_epoch": args.warmup_epochs,
                "checkpoint": str(shared_warmup_path), "seed": args.seed,
                "shared_items": ["model", "optimizer", "scheduler", "amp_scaler",
                                 "python_numpy_torch_rng", "train_loader_generator"],
            }, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        print(
            f"[C0 WARMUP] ISIC{year}: fresh E1-E{args.warmup_epochs}; "
            f"then C0 continues to E{args.epochs} and provides the common branch point",
            flush=True,
        )

    train_fields = [
        "epoch", "phase", "lr", "seconds", "total", "bce_raw_mean", "bce_weighted",
        "uncertainty_term", "bce_over_c", "sigma_mean", "sigma_std",
        "effective_weight_mean", "effective_weight_min", "effective_weight_max",
        "alpha_mean", "alpha_std", "c", "c_min", "c_max", "sigma_min", "sigma_max",
        "alpha_P1", "alpha_P2", "alpha_P3", "alpha_P4",
        "c_P1", "c_P2", "c_P3", "c_P4",
        "sigma_P1", "sigma_P2", "sigma_P3", "sigma_P4",
        "sigma_std_P1", "sigma_std_P2", "sigma_std_P3", "sigma_std_P4",
        "weight_P1", "weight_P2", "weight_P3", "weight_P4",
        "bce_P1", "bce_P2", "bce_P3", "bce_P4",
        "bce_weighted_P1", "bce_weighted_P2", "bce_weighted_P3", "bce_weighted_P4",
        "uncertainty_term_P1", "uncertainty_term_P2", "uncertainty_term_P3", "uncertainty_term_P4",
        "grad_norm",
    ]
    with (outdir / "logs" / "training_losses.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        csv.DictWriter(f, fieldnames=train_fields).writeheader()

    eval_epochs = sorted(set(range(args.eval_every, args.epochs + 1, args.eval_every)) | {args.epochs})
    calibrated = (mode == "C0")
    c_value = args.fixed_c if mode == "C0" else args.warmup_c
    calibration_meta = None
    if mode == "C0":
        calibration_meta = {
            "dataset": f"ISIC{year}", "mode": "C0",
            "calibration_split": "not applicable; fixed baseline",
            "c_final": float(args.fixed_c),
            "c_granularity": "one scalar shared across all images and four sources",
            "alpha": "original RPI alpha, unchanged",
            "GT_used_for_calibration": False,
        }
        (outdir / "calibration.json").write_text(
            json.dumps(calibration_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        if mode != "C0" and epoch == args.warmup_epochs + 1:
            # All adaptive coefficients are estimated from the exact same C0 E5 model.
            c_value, calibration_meta = calibrate(
                mode, model, calib_loader, q_cache, device, args, outdir, year
            )
            # Calibration is inference-only. Restore the common post-E5 RNG state so
            # every branch starts E6 with the same stochastic state as C0.
            restore_rng_state(shared_state["rng_state"])
            calibrated = True

        phase = "fixed_c" if mode == "C0" else ("adaptive_source_c" if mode == "C5" else "adaptive_global_c")
        model.train()
        sums = {key: 0.0 for key in train_fields if key not in ("epoch", "phase", "lr", "seconds")}
        n_batches = 0
        start = time.time()

        for batch in tqdm(train_loader, desc=f"[ISIC{year} {mode}] E{epoch}/{args.epochs}"):
            image = batch["image"].to(device, non_blocking=True)
            pseudo = batch["pseudo"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_context = torch.autocast("cuda", enabled=True) if use_amp else nullcontext()
            with amp_context:
                output = model(image, pseudo)
                losses = criterion(output["logits"], output["uncertainty_raw"], pseudo, c_value)

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            for key, value in losses.items():
                if key in sums:
                    sums[key] += float(value.detach())
            sums["grad_norm"] += float(grad_norm.detach() if torch.is_tensor(grad_norm) else grad_norm)
            n_batches += 1

        scheduler.step()
        row = {
            "epoch": epoch, "phase": phase, "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - start,
            **{key: value / max(n_batches, 1) for key, value in sums.items()},
        }
        append_rows(outdir / "logs" / "training_losses.csv", [row], train_fields)
        print(
            f"[TRAIN] ISIC{year} {mode} E{epoch:02d}/{args.epochs} "
            f"phase={phase} loss={row['total']:.5f} BCE={row['bce_raw_mean']:.5f} "
            f"sigma={row['sigma_mean']:.5f} weight={row['effective_weight_mean']:.5f} "
            f"alpha={row['alpha_mean']:.5f} c={np.asarray(c_value).tolist()}",
            flush=True,
        )

        if epoch in eval_epochs:
            evaluate(model, test_loader, device, epoch, outdir, args)

        # Save the exact C0 E5 branch point once. This includes optimizer/scheduler/
        # scaler and RNG/data-loader generator states, not only model weights, so
        # all ablations begin E6 from the same training state.
        if mode == "C0" and epoch == args.warmup_epochs:
            shared_payload = {
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_state": capture_rng_state(),
                "train_loader_generator_state": train_generator.get_state().cpu(),
                "seed": args.seed, "dataset": f"ISIC{year}",
                "source_mode": "C0", "fixed_c": args.fixed_c,
                "config": config,
            }
            torch.save(shared_payload, shared_warmup_path)
            print(f"[SHARED E5 SAVED] {shared_warmup_path}", flush=True)

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "mode": mode, "dataset": f"ISIC{year}",
                "seed": args.seed, "c": np.asarray(c_value).tolist(), "calibration": calibration_meta,
                "config": config,
            }, outdir / "checkpoints" / f"epoch_{epoch:03d}.pth")

    print(f"[DONE] {year} {mode}: {outdir}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[40, 42, 44])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--alpha-min", type=float, default=0.5)
    p.add_argument("--alpha-max", type=float, default=1.5)
    p.add_argument("--max-sigma", type=float, default=10.0)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--attention-size", type=int, default=14)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fixed-c", type=float, default=0.5)
    p.add_argument("--warmup-c", type=float, default=0.5)
    p.add_argument("--scale-eps", type=float, default=1e-8)
    p.add_argument("--c-ref", type=float, default=0.5)
    p.add_argument("--s-ref", type=float, default=0.20)
    p.add_argument("--beta-source", type=float, default=0.5,
                   help="Source relative calibration strength for C5; default 0.5")
    p.add_argument("--c-min", type=float, default=0.4)
    p.add_argument("--c-max", type=float, default=1.5)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.3, 0.4])
    p.add_argument("--component-filter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--centrality-weight", type=float, default=0.35)
    p.add_argument("--centrality-sigma", type=float, default=0.65)
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--data-root", type=Path, default=Path("data/ISIC2018"))
    p.add_argument("--dataset", type=int, choices=(2017, 2018), default=2018)
    p.add_argument("--modes", nargs="+", choices=ABLATIONS, default=["C0", "C5"])
    p.add_argument("--quality-csv", type=Path, default=None,
                   help="Optional precomputed Q CSV. Otherwise compute Q from training SLIC/pseudo-labels.")
    args = p.parse_args()
    if args.eval_every < 1 or args.save_every < 1 or args.batch_size < 1 or args.workers < 0:
        p.error("Invalid evaluation/save interval, batch size or workers")
    if len(set(args.modes)) != len(args.modes):
        p.error("Duplicate modes")
    if "C0" in args.modes and args.modes[0] != "C0":
        p.error("C0 must run before adaptive modes")
    if args.epochs <= args.warmup_epochs:
        p.error("epochs must be greater than warmup-epochs")
    if args.warmup_epochs < 1:
        p.error("warmup-epochs must be >=1")
    if args.fixed_c <= 0 or args.warmup_c <= 0 or args.c_ref <= 0:
        p.error("c values must be positive")
    if args.c_min <= 0 or args.c_max < args.c_min:
        p.error("invalid c bounds")
    if args.scale_eps <= 0:
        p.error("scale-eps must be positive")
    if not np.isfinite(args.beta_source) or args.beta_source < 0:
        p.error("beta-source must be finite and non-negative")
    if args.s_ref < 0:
        p.error("s-ref must be non-negative")
    if any(not 0 < t < 1 for t in args.thresholds):
        p.error("thresholds must be in (0,1)")
    return args


def main():
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds supplied")
    global DATA_ROOT, C4_LAMBDA_GLOBAL, C5_LAMBDA_GLOBAL
    DATA_ROOT = args.data_root
    year = args.dataset
    C4_LAMBDA_GLOBAL = C5_LAMBDA_GLOBAL = 4.0 if year == 2018 else 3.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}", flush=True)
    print(
        f"[PROTOCOL] ISIC-{year} | seeds={args.seeds} | modes={args.modes} | "
        f"epochs={args.epochs} | shared warm-up E1-E{args.warmup_epochs}",
        flush=True,
    )
    print(
        f"[C] C0 fixed={args.fixed_c}; C2-C4 lambda={C4_LAMBDA_GLOBAL}; "
        f"C5 lambda={C5_LAMBDA_GLOBAL}; beta_source={args.beta_source}; "
        f"c_ref={args.c_ref}; s_ref={args.s_ref}; bounds=[{args.c_min},{args.c_max}]",
        flush=True,
    )
    print(
        f"[WEIGHTS] For each seed: C0 starts at E1 and saves E{args.warmup_epochs}. "
        f"Adaptive modes restore that model/optimizer/scheduler/scaler/RNG state "
        f"and train E{args.warmup_epochs + 1}-E{args.epochs}.",
        flush=True,
    )

    manifest = []
    for seed in args.seeds:
        args.seed = int(seed)
        print(f"\n========== START SEED {seed} ==========", flush=True)
        for mode in args.modes:
            train_one(year, mode, args, device)
            manifest.append({
                "seed": seed,
                "mode": mode,
                "output_dir": str(args.output / f"ISIC{year}" / mode / f"seed_{seed}"),
            })

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["seed", "mode", "output_dir"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    main()

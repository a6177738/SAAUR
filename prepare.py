"""Generate training-only pseudo-labels and the shared SLIC structural anchor."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import slic
from tqdm import tqdm

from saaur.data import SIZE, SOURCES, image_paths, read_rgb, structural_quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data/ISIC2018"))
    p.add_argument("--sources", nargs="+", choices=(*SOURCES, "slic"), default=[*SOURCES, "slic"])
    p.add_argument("--dino-checkpoint", type=Path, default=Path("pretrained/dino_vitbase8_pretrain.pth"))
    p.add_argument("--moco-checkpoint", type=Path, default=Path("pretrained/vit-b-300ep.pth.tar"))
    p.add_argument("--dino-repo", default="facebookresearch/dino:main",
                   help="Official torch.hub entry or local DINO checkout")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = p.parse_args()
    files = image_paths(args.data_root / "train/images")
    # Do not overwrite existing labels or SLIC arrays silently.
    for source in args.sources:
        target = args.data_root / ("train/slic" if source == "slic" else f"train/pseudo/{source}")
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"Nonempty output directory: {target}; select only missing --sources")
    models = {}
    if any(s in args.sources for s in ("P1", "P2")):
        from saaur.pseudo import vit
        if args.device is not None:
            vit.DEVICE = __import__("torch").device(args.device)
        if "P1" in args.sources:
            models["P1"] = vit.load_dino(args.dino_checkpoint, args.dino_repo)
        if "P2" in args.sources:
            models["P2"] = vit.load_mocov3_vit(str(args.moco_checkpoint))
    if "P3" in args.sources:
        from saaur.pseudo.traditional import make_pseudo_label
    if "P4" in args.sources:
        from saaur.pseudo.region_graph import python_region_graph_mask
    for path in tqdm(files, desc="Training pseudo-labels"):
        rgb = read_rgb(path)
        for source in args.sources:
            folder = args.data_root / ("train/slic" if source == "slic" else f"train/pseudo/{source}")
            folder.mkdir(parents=True, exist_ok=True)
            if source == "slic":
                labels = slic(rgb, n_segments=400, compactness=10.0, sigma=0,
                              convert2lab=True, channel_axis=-1, start_label=0)
                np.save(folder / f"{path.stem}.npy", labels.astype(np.int32), allow_pickle=False)
                continue
            if source in ("P1", "P2"):
                image = vit.read_rgb_tensor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                extract = vit.extract_dino_features if source == "P1" else vit.extract_timm_vit_features
                features = extract(models[source], image)
                probs, _, _ = vit.cluster_feature_map(features, k=3)
                selected = vit.resize_soft(probs[vit.select_foreground_cluster(probs)])
                mask = np.clip(255 * selected * vit.largest_component((selected >= 0.5).astype(np.uint8)), 0, 255).astype(np.uint8)
            elif source == "P3":
                _, mask, _ = make_pseudo_label(rgb)
            else:
                mask = python_region_graph_mask(rgb, n_segments=400, compactness=10.0)
            if not cv2.imwrite(str(folder / f"{path.stem}.png"), mask):
                raise OSError(f"Could not write {folder / path.stem}")
    # Export Q only when all four sources and SLIC are available.
    if all((args.data_root / f"train/pseudo/{s}").is_dir() for s in SOURCES) and (args.data_root / "train/slic").is_dir():
        from saaur.data import FourSourceISIC
        ds = FourSourceISIC(args.data_root)
        rows = []
        for batch in tqdm(ds, desc="Structural Q"):
            for j, source in enumerate(SOURCES):
                rows.append({"image": batch["name"], "source": source,
                             "Q": structural_quality(batch["pseudo"][j].numpy(), batch["region"].numpy())})
        with (args.data_root / "train/structural_quality.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "source", "Q"])
            w.writeheader(); w.writerows(rows)
    (args.data_root / "train/preparation.json").write_text(json.dumps({
        "sources_generated": args.sources, "size": SIZE,
        "P4_implementation": "local Python SLED-inspired region graph; not official Java merging",
        "ground_truth_used": False}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

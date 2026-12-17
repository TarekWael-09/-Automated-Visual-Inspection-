"""Audit MVTec AD folder structure, counts, defect directories and ground-truth masks."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from PIL import Image
from .data import CATEGORIES, image_files


def inspect_category(root: Path, category: str):
    base = root / category
    train_good = image_files(base / "train" / "good")
    test_root, gt_root = base / "test", base / "ground_truth"
    defect_counts = {}
    mask_counts = {}
    missing_masks = []
    dims = {}
    for folder in sorted(p for p in test_root.iterdir() if p.is_dir()) if test_root.exists() else []:
        defect = folder.name
        files = image_files(folder)
        defect_counts[defect] = len(files)
        if defect != "good":
            masks = image_files(gt_root / defect)
            mask_counts[defect] = len(masks)
            available = {p.stem.removesuffix("_mask") for p in masks}
            for image_path in files:
                if image_path.stem not in available:
                    missing_masks.append(str(image_path.relative_to(root)))
        for p in files[: min(len(files), 20)]:
            try:
                with Image.open(p) as im:
                    dims[f"{defect}/{p.name}"] = list(im.size)
            except Exception as exc:
                dims[f"{defect}/{p.name}"] = f"ERROR: {exc}"
    return {
        "category": category,
        "train_good_images": len(train_good),
        "test_images_by_class": defect_counts,
        "ground_truth_masks_by_defect": mask_counts,
        "missing_or_unmatched_masks": missing_masks,
        "sampled_image_dimensions_first_20_per_type": dims,
        "folder_structure_present": all((base / p).exists() for p in ["train/good", "test", "ground_truth"]),
    }


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="Root folder containing pill/ and capsule/")
    parser.add_argument("--output", default="results/dataset_audit.json")
    parser.add_argument("--archive", default=None, help="Optional original archive path for SHA-256 capture")
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Dataset root does not exist: {root}")
    report = {
        "dataset": "MVTec AD original release (CVPR 2019 lineage)",
        "categories": [inspect_category(root, c) for c in CATEGORIES],
        "license": "CC BY-NC-SA 4.0; non-commercial; comply with ShareAlike and attribution terms",
        "official_source": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
        "note": "This report is generated from the local files; it does not infer or hard-code dataset counts.",
    }
    if args.archive:
        archive = Path(args.archive).expanduser().resolve()
        report["archive_sha256"] = sha256(archive)
        report["archive_name"] = archive.name
        report["archive_bytes"] = archive.stat().st_size
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

"""MVTec AD loading helpers for the pill/capsule benchmark."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CATEGORIES = ("pill", "capsule")

@dataclass
class ImageRecord:
    path: Path
    label: int
    mask_path: Optional[Path]
    defect_type: str


def image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def get_train_records(data_root: str | Path, category: str) -> list[ImageRecord]:
    folder = Path(data_root) / category / "train" / "good"
    files = image_files(folder)
    if not files:
        raise FileNotFoundError(f"No training images found in {folder}")
    return [ImageRecord(p, 0, None, "good") for p in files]


def get_test_records(data_root: str | Path, category: str) -> list[ImageRecord]:
    cat_root = Path(data_root) / category
    test_root = cat_root / "test"
    gt_root = cat_root / "ground_truth"
    if not test_root.exists():
        raise FileNotFoundError(f"Missing test directory: {test_root}")
    records: list[ImageRecord] = []
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        defect = defect_dir.name
        for image_path in image_files(defect_dir):
            if defect == "good":
                records.append(ImageRecord(image_path, 0, None, "good"))
                continue
            candidates = [
                gt_root / defect / f"{image_path.stem}_mask.png",
                gt_root / defect / f"{image_path.stem}.png",
            ]
            mask = next((p for p in candidates if p.exists()), None)
            if mask is None:
                raise FileNotFoundError(
                    f"Missing ground-truth mask for anomalous test image: {image_path}; checked: {candidates}"
                )
            records.append(ImageRecord(image_path, 1, mask, defect))
    if not records:
        raise RuntimeError(f"No test images discovered under {test_root}")
    return records


class MVTecDataset(Dataset):
    def __init__(self, records: list[ImageRecord], image_size: int = 224, perturb: Optional[dict] = None):
        self.records = records
        self.image_size = image_size
        self.perturb = perturb or {}
        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as im:
            im = im.convert("RGB")
            brightness = float(self.perturb.get("brightness", 1.0))
            contrast = float(self.perturb.get("contrast", 1.0))
            sigma = float(self.perturb.get("noise_sigma", 0.0))
            if brightness != 1.0:
                im = ImageEnhance.Brightness(im).enhance(brightness)
            if contrast != 1.0:
                im = ImageEnhance.Contrast(im).enhance(contrast)
            if sigma > 0:
                rng = np.random.default_rng(int(self.perturb.get("seed", 0)) + index)
                arr = np.asarray(im).astype(np.float32)
                arr = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape), 0, 255).astype(np.uint8)
                im = Image.fromarray(arr, mode="RGB")
            image = self.image_transform(im)
        if record.mask_path is None:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        else:
            with Image.open(record.mask_path) as m:
                m = m.convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
                mask = (np.asarray(m) > 0).astype(np.uint8)
        return {
            "image": image,
            "label": torch.tensor(record.label, dtype=torch.int64),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "path": str(record.path),
            "defect_type": record.defect_type,
        }

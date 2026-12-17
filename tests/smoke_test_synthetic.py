"""Small local smoke test; uses synthetic images only, never benchmark data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import get_train_records, get_test_records
from src.audit import inspect_category
from src.metrics import safe_auc, threshold_metrics, aupro_score


def save_image(path: Path, value: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((24, 24, 3), value, dtype=np.uint8)).save(path)


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for category in ("pill", "capsule"):
            for idx in range(4):
                save_image(root / category / "train/good" / f"train_{idx}.png", 120)
            save_image(root / category / "test/good/good_0.png", 120)
            save_image(root / category / "test/crack/crack_0.png", 200)
            mask = root / category / "ground_truth/crack/crack_0_mask.png"
            mask.parent.mkdir(parents=True, exist_ok=True)
            arr = np.zeros((24, 24), dtype=np.uint8); arr[8:16, 8:16] = 255
            Image.fromarray(arr).save(mask)
            assert len(get_train_records(root, category)) == 4
            test_records = get_test_records(root, category)
            assert len(test_records) == 2 and sum(x.label for x in test_records) == 1
            audit = inspect_category(root, category)
            assert audit["train_good_images"] == 4
            assert audit["missing_or_unmatched_masks"] == []

        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        assert safe_auc(labels, scores) == 1.0
        p, r, f1 = threshold_metrics(labels, scores, 0.5)
        assert (p, r, f1) == (1.0, 1.0, 1.0)
        masks = np.zeros((2, 8, 8), dtype=np.uint8); masks[1, 2:6, 2:6] = 1
        maps = masks.astype(np.float32)
        assert aupro_score(masks, maps) > 0.99

        # A missing abnormal mask must stop the data pipeline, not be treated as all-normal.
        (root / "pill/ground_truth/crack/crack_0_mask.png").unlink()
        try:
            get_test_records(root, "pill")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing abnormal mask was not rejected")

    print("Synthetic smoke test passed. No official MVTec data or benchmark results were generated.")


if __name__ == "__main__":
    main()

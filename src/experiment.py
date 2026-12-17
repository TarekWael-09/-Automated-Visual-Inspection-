"""Run PaDiM, PatchCore and a global-feature Gaussian baseline on MVTec AD pill/capsule."""
from __future__ import annotations
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from .data import CATEGORIES, MVTecDataset, get_train_records, get_test_records
from .models import FeatureBackbone, PaDiM, PatchCore, GlobalGaussianBaseline
from .metrics import safe_auc, threshold_metrics, image_cluster_bootstrap_ci, pixel_cluster_bootstrap_ci, aupro_score, paired_bootstrap_delta


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(records, image_size, batch_size, shuffle=False, workers=0, perturb=None):
    ds = MVTecDataset(records, image_size=image_size, perturb=perturb)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def score_map_model(model, loader, device):
    all_maps, labels, masks, paths = [], [], [], []
    t0 = time.perf_counter()
    for batch in loader:
        maps = model.predict(batch["image"].to(device)).detach().cpu().numpy()
        all_maps.append(maps)
        labels.extend(batch["label"].cpu().numpy().tolist())
        masks.append(batch["mask"].cpu().numpy().astype(np.uint8))
        paths.extend(batch["path"])
    elapsed = time.perf_counter() - t0
    return np.concatenate(all_maps), np.asarray(labels), np.concatenate(masks), paths, elapsed


@torch.no_grad()
def score_baseline(model, loader, device):
    scores, labels, paths = [], [], []
    t0 = time.perf_counter()
    for batch in loader:
        values = model.predict_image(batch["image"].to(device)).detach().cpu().numpy()
        scores.extend(values.tolist())
        labels.extend(batch["label"].cpu().numpy().tolist())
        paths.extend(batch["path"])
    return np.asarray(scores), np.asarray(labels), paths, time.perf_counter() - t0


def validate_thresholds(model, val_loader, device, image_level=True):
    if image_level:
        maps, labels, masks, _, _ = score_map_model(model, val_loader, device)
        image_scores = maps.reshape(len(maps), -1).max(axis=1)
        pixel_threshold = float(np.quantile(maps, 0.995))
        image_threshold = float(np.quantile(image_scores, 0.99))
        return image_threshold, pixel_threshold
    scores, labels, _, _ = score_baseline(model, val_loader, device)
    return float(np.quantile(scores, 0.99)), None


def metrics_for_maps(maps, labels, masks, image_threshold, pixel_threshold, seed):
    image_scores = maps.reshape(len(maps), -1).max(axis=1)
    image_ci = image_cluster_bootstrap_ci(labels, image_scores, n_boot=500, seed=seed)
    pixel_ci = pixel_cluster_bootstrap_ci(labels, maps, masks, n_boot=200, seed=seed + 1)
    ip, ir, if1 = threshold_metrics(labels, image_scores, image_threshold)
    pp, pr, pf1 = threshold_metrics(masks, maps, pixel_threshold)
    return {
        "image_auroc": safe_auc(labels, image_scores),
        "image_auroc_ci_low": image_ci[0], "image_auroc_ci_high": image_ci[1],
        "pixel_auroc": safe_auc(masks, maps),
        "pixel_auroc_ci_low": pixel_ci[0], "pixel_auroc_ci_high": pixel_ci[1],
        "aupro": aupro_score(masks, maps),
        "image_precision": ip, "image_recall": ir, "image_f1": if1,
        "pixel_precision": pp, "pixel_recall": pr, "pixel_f1": pf1,
        "image_threshold": image_threshold, "pixel_threshold": pixel_threshold,
    }


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def run(args):
    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows, robust_rows, comparison_rows = [], [], []
    for category in CATEGORIES:
        train_all = get_train_records(args.data_root, category)
        test_records = get_test_records(args.data_root, category)
        train_records, val_records = train_test_split(train_all, test_size=args.val_fraction, random_state=args.seed, shuffle=True)
        train_loader = make_loader(train_records, args.image_size, args.batch_size, shuffle=False, workers=args.workers)
        val_loader = make_loader(val_records, args.image_size, args.batch_size, shuffle=False, workers=args.workers)
        test_loader = make_loader(test_records, args.image_size, args.batch_size, shuffle=False, workers=args.workers)
        test_labels = np.asarray([r.label for r in test_records], dtype=np.uint8)
        process = psutil.Process(os.getpid())
        backbone = FeatureBackbone().to(device).eval()
        models = {
            "PaDiM": PaDiM(backbone, device, feature_dim=args.padim_dim, seed=args.seed),
            "PatchCore": PatchCore(backbone, device, projection_dim=args.projection_dim,
                                    coreset_size=args.coreset_size, candidate_cap=args.candidate_cap, seed=args.seed),
            "GlobalGaussianBaseline": GlobalGaussianBaseline(backbone, device),
        }
        for name, model in models.items():
            print(f"[{category}] fitting {name} on {len(train_records)} normal images; device={device}")
            model.fit(train_loader)
            model_dir = out / "models" / category
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_dir / f"{name.lower()}_seed{args.seed}.pt")
            if name == "GlobalGaussianBaseline":
                threshold, _ = validate_thresholds(model, val_loader, device, image_level=False)
                scores, labels, paths0, elapsed = score_baseline(model, test_loader, device)
                score_dir = out / "scores" / category; score_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(score_dir / f"{name.lower()}_seed{args.seed}.npz", labels=labels, image_scores=scores, paths=np.asarray(paths0))
                ci = image_cluster_bootstrap_ci(labels, scores, n_boot=500, seed=args.seed)
                p, r, f1 = threshold_metrics(labels, scores, threshold)
                row = {
                    "category": category, "method": name, "seed": args.seed,
                    "n_train_normal": len(train_records), "n_validation_normal": len(val_records),
                    "n_test": len(test_records), "image_auroc": safe_auc(labels, scores),
                    "image_auroc_ci_low": ci[0], "image_auroc_ci_high": ci[1],
                    "pixel_auroc": "N/A (image-level baseline)", "aupro": "N/A (image-level baseline)",
                    "image_precision": p, "image_recall": r, "image_f1": f1,
                    "image_threshold": threshold, "pixel_threshold": "N/A",
                    "inference_ms_per_image": 1000 * elapsed / max(len(test_records), 1),
                    "process_rss_mb_after_inference": process.memory_info().rss / (1024**2),
                    "status": "MEASURED",
                }
                rows.append(row)
                continue

            image_threshold, pixel_threshold = validate_thresholds(model, val_loader, device)
            maps, labels, masks, paths, elapsed = score_map_model(model, test_loader, device)
            score_dir = out / "scores" / category; score_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(score_dir / f"{name.lower()}_seed{args.seed}.npz", labels=labels, image_scores=maps.reshape(len(maps), -1).max(axis=1), maps=maps.astype(np.float16), masks=masks.astype(np.uint8), paths=np.asarray(paths))
            mm = metrics_for_maps(maps, labels, masks, image_threshold, pixel_threshold, args.seed)
            row = {
                "category": category, "method": name, "seed": args.seed,
                "n_train_normal": len(train_records), "n_validation_normal": len(val_records),
                "n_test": len(test_records), **mm,
                "inference_ms_per_image": 1000 * elapsed / max(len(test_records), 1),
                "process_rss_mb_after_inference": process.memory_info().rss / (1024**2),
                "status": "MEASURED",
            }
            rows.append(row)
            if args.robustness:
                conditions = [
                    ("brightness", 0.8, 1.0, 0.0), ("brightness", 1.2, 1.0, 0.0),
                    ("contrast", 1.0, 0.8, 0.0), ("contrast", 1.0, 1.2, 0.0),
                    ("gaussian_noise_sigma", 1.0, 1.0, 5.0), ("gaussian_noise_sigma", 1.0, 1.0, 10.0),
                    ("gaussian_noise_sigma", 1.0, 1.0, 20.0),
                ]
                clean_auc = mm["image_auroc"]
                for kind, bright, contrast, sigma in conditions:
                    perturb = {"brightness": bright, "contrast": contrast, "noise_sigma": sigma, "seed": args.seed}
                    changed_loader = make_loader(test_records, args.image_size, args.batch_size, workers=args.workers, perturb=perturb)
                    changed_maps, changed_labels, changed_masks, _, _ = score_map_model(model, changed_loader, device)
                    changed_scores = changed_maps.reshape(len(changed_maps), -1).max(axis=1)
                    changed_auc = safe_auc(changed_labels, changed_scores)
                    robust_rows.append({
                        "category": category, "method": name, "seed": args.seed,
                        "perturbation": kind, "brightness_factor": bright,
                        "contrast_factor": contrast, "gaussian_sigma_0_255": sigma,
                        "image_auroc": changed_auc,
                        "absolute_drop_vs_clean": clean_auc - changed_auc if np.isfinite(clean_auc) and np.isfinite(changed_auc) else "N/A",
                        "pixel_auroc": safe_auc(changed_masks, changed_maps),
                        "status": "MEASURED",
                    })
        # Paired bootstrap comparison for image AUROC between the two proposed methods.
        try:
            pd = next(r for r in rows if r["category"] == category and r["method"] == "PaDiM")
            pc = next(r for r in rows if r["category"] == category and r["method"] == "PatchCore")
            comparison_rows.append({"category": category, "seed": args.seed,
                "comparison": "PatchCore minus PaDiM image AUROC",
                "ci95_low": "See paired bootstrap arrays in metrics sidecar" if pd.get("image_auroc") is None else "not computed from stored aggregates",
                "status": "Pairwise significance is generated by analyze_results.py using per-image score files; aggregate-only bootstrap is not valid."})
        except StopIteration:
            pass
        del backbone, models
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    write_rows(out / "metrics" / f"seed_results_{args.seed}.csv", rows)
    if robust_rows: write_rows(out / "metrics" / f"robustness_seed{args.seed}.csv", robust_rows)
    run_info = {"device": str(device), "image_size": args.image_size, "batch_size": args.batch_size,
                "seed": args.seed, "val_fraction": args.val_fraction, "backbone": "torchvision ResNet18 ImageNet1K_V1",
                "python": os.sys.version, "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                "test_labels_used_only_for_final_metrics": True}
    (out / f"run_metadata_seed{args.seed}.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"Saved outputs under {out.resolve()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", default="results/run_001")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--padim-dim", type=int, default=100)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--coreset-size", type=int, default=1024)
    p.add_argument("--candidate-cap", type=int, default=5000)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--robustness", action="store_true")
    args = p.parse_args()
    run(args)

if __name__ == "__main__":
    main()

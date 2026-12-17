"""Evaluation metrics and image-cluster bootstrap utilities."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, auc
from scipy import ndimage


def safe_auc(y_true, scores):
    y = np.asarray(y_true).astype(np.uint8).ravel()
    s = np.asarray(scores).astype(np.float64).ravel()
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def threshold_metrics(y_true, scores, threshold):
    pred = (np.asarray(scores).ravel() >= float(threshold)).astype(np.uint8)
    p, r, f1, _ = precision_recall_fscore_support(
        np.asarray(y_true).ravel().astype(np.uint8), pred,
        average="binary", zero_division=0
    )
    return float(p), float(r), float(f1)


def image_cluster_bootstrap_ci(labels, scores, n_boot=500, seed=123):
    """Stratified image-level bootstrap CI for image AUROC."""
    labels = np.asarray(labels).astype(np.uint8)
    scores = np.asarray(scores).astype(np.float64)
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(labels == 0)
    pos = np.flatnonzero(labels == 1)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(neg, len(neg), replace=True), rng.choice(pos, len(pos), replace=True)])
        vals.append(safe_auc(labels[idx], scores[idx]))
    vals = np.asarray(vals)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def pixel_cluster_bootstrap_ci(labels, maps, masks, n_boot=200, seed=123):
    """Cluster bootstrap: resample test images within image classes, then pool pixels."""
    labels = np.asarray(labels).astype(np.uint8)
    maps = np.asarray(maps, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(neg, len(neg), replace=True), rng.choice(pos, len(pos), replace=True)])
        vals.append(safe_auc(masks[idx], maps[idx]))
    vals = np.asarray(vals)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def aupro_score(masks, anomaly_maps, max_fpr=0.30, n_thresholds=100):
    """Approximate AUPRO: integrate mean connected-region overlap up to max FPR."""
    masks = (np.asarray(masks) > 0).astype(np.uint8)
    scores = np.asarray(anomaly_maps, dtype=np.float32)
    if masks.ndim != 3 or scores.shape != masks.shape:
        raise ValueError("masks and anomaly_maps must have equal [N,H,W] shape")
    region_masks = []
    total_normal = int((masks == 0).sum())
    for image_index, mask in enumerate(masks):
        labels, count = ndimage.label(mask)
        for region_id in range(1, count + 1):
            region_masks.append((image_index, labels == region_id))
    if not region_masks or total_normal == 0:
        return float("nan")
    thresholds = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_thresholds)))
    fprs, pros = [], []
    normal_pixels = (masks == 0)
    for threshold in thresholds:
        pred = scores >= threshold
        overlaps = [float((pred[image_index] & reg).sum() / max(int(reg.sum()), 1)) for image_index, reg in region_masks]
        fpr = float((pred & normal_pixels).sum() / total_normal)
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))
    # Collapse repeated FPR values by retaining the maximum observed region overlap.
    points = {}
    for fp, pro in zip(fprs, pros):
        points[float(fp)] = max(points.get(float(fp), 0.0), float(pro))
    x_all = np.asarray(sorted(points.keys()), dtype=np.float64)
    y_all = np.asarray([points[x] for x in x_all], dtype=np.float64)
    keep = x_all <= max_fpr
    if not np.any(keep):
        return 0.0
    x, y = x_all[keep], y_all[keep]
    if x[0] > 0:
        x, y = np.insert(x, 0, 0.0), np.insert(y, 0, y[0])
    if x[-1] < max_fpr:
        end_y = float(np.interp(max_fpr, x_all, y_all))
        x, y = np.append(x, max_fpr), np.append(y, end_y)
    return float(min(1.0, max(0.0, auc(x, y) / max_fpr)))


def paired_bootstrap_delta(a, b, labels, n_boot=1000, seed=321):
    """95% CI and two-sided bootstrap sign probability for paired image AUROC delta b-a."""
    labels = np.asarray(labels).astype(np.uint8)
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), float("nan"), float("nan")
    deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(neg, len(neg), replace=True), rng.choice(pos, len(pos), replace=True)])
        deltas.append(safe_auc(labels[idx], b[idx]) - safe_auc(labels[idx], a[idx]))
    d = np.asarray(deltas)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(lo), float(hi), float(min(p, 1.0))

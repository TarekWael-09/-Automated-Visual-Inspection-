"""Compact, reproducible PaDiM/PatchCore-style models and a global Gaussian baseline.

This is a resource-aware course-project implementation, not the authors' official code.
The exact architecture and approximations are documented in the project README/paper.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.neighbors import NearestNeighbors


class FeatureBackbone(nn.Module):
    """ImageNet ResNet-18 features from layer2/layer3 at a common spatial scale."""
    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        f2 = self.layer2(x)          # B x 128 x 28 x 28 for 224 input
        f3 = self.layer3(f2)         # B x 256 x 14 x 14
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


def _feature_batches(backbone, loader, device):
    backbone.eval()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        yield backbone(x).detach()


class PaDiM:
    """Patch-wise Gaussian modelling with Mahalanobis anomaly maps."""
    def __init__(self, backbone, device: torch.device, feature_dim: int = 100, seed: int = 42, reg: float = 0.01):
        self.backbone, self.device = backbone, device
        self.feature_dim, self.seed, self.reg = feature_dim, seed, reg
        self.indices = None
        self.mean = self.chol = None
        self.map_shape = None

    def fit(self, loader):
        rng = np.random.default_rng(self.seed)
        sum_x = sum_xx = None
        n = 0
        for feats in _feature_batches(self.backbone, loader, self.device):
            b, c, h, w = feats.shape
            if self.indices is None:
                self.indices = np.sort(rng.choice(c, size=min(self.feature_dim, c), replace=False))
                self.map_shape = (h, w)
            selected = feats[:, self.indices.tolist(), :, :].float().cpu().numpy()
            x = selected.transpose(0, 2, 3, 1).reshape(b, h * w, -1).astype(np.float64)
            if sum_x is None:
                d = x.shape[-1]
                sum_x = np.zeros((h * w, d), dtype=np.float64)
                sum_xx = np.zeros((h * w, d, d), dtype=np.float64)
            sum_x += x.sum(axis=0)
            sum_xx += np.einsum("bpd,bpe->pde", x, x, optimize=True)
            n += b
        if n < 2:
            raise ValueError("PaDiM requires at least two normal training images")
        mean = sum_x / n
        cov = (sum_xx - n * np.einsum("pi,pj->pij", mean, mean)) / (n - 1)
        cov += self.reg * np.eye(cov.shape[-1], dtype=np.float64)[None, :, :]
        # Numerical stabilization before Cholesky factorization.
        chol = np.linalg.cholesky(cov + 1e-6 * np.eye(cov.shape[-1])[None, :, :])
        self.mean = torch.from_numpy(mean.astype(np.float32)).to(self.device)
        self.chol = torch.from_numpy(chol.astype(np.float32)).to(self.device)
        return self

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images.to(self.device))
        b, _, h, w = feats.shape
        x = feats[:, self.indices.tolist(), :, :].permute(0, 2, 3, 1).reshape(b, h * w, -1)
        maps = []
        for i in range(b):
            delta = (x[i] - self.mean).unsqueeze(-1)  # P x D x 1
            whitened = torch.linalg.solve_triangular(self.chol, delta, upper=False)
            score = whitened.square().sum(dim=(1, 2)).reshape(1, 1, h, w)
            maps.append(F.interpolate(score, size=images.shape[-2:], mode="bilinear", align_corners=False)[0, 0])
        return torch.stack(maps, dim=0)

    def save(self, path: str | Path):
        torch.save({"indices": self.indices, "mean": self.mean.cpu(), "chol": self.chol.cpu(),
                    "map_shape": self.map_shape, "feature_dim": self.feature_dim, "seed": self.seed}, path)


class PatchCore:
    """Patch-feature memory bank with a deterministic k-centre greedy coreset and 1-NN scoring."""
    def __init__(self, backbone, device: torch.device, projection_dim: int = 128, coreset_size: int = 1024,
                 candidate_cap: int = 5000, seed: int = 42):
        self.backbone, self.device = backbone, device
        self.projection_dim, self.coreset_size = projection_dim, coreset_size
        self.candidate_cap, self.seed = candidate_cap, seed
        self.projection = None
        self.memory_bank = None
        self.nn = None

    def _project(self, feats: torch.Tensor) -> torch.Tensor:
        if self.projection is None:
            g = torch.Generator(device="cpu").manual_seed(self.seed)
            in_dim = feats.shape[1]
            p = torch.randn(in_dim, self.projection_dim, generator=g) / math.sqrt(self.projection_dim)
            self.projection = p.to(self.device)
        return torch.einsum("bchw,cd->bdhw", feats, self.projection)

    def fit(self, loader):
        rng = np.random.default_rng(self.seed)
        candidates = []
        seen = 0
        for feats in _feature_batches(self.backbone, loader, self.device):
            projected = self._project(feats).permute(0, 2, 3, 1).reshape(-1, self.projection_dim).cpu().numpy()
            for row in projected:
                seen += 1
                if len(candidates) < self.candidate_cap:
                    candidates.append(row.copy())
                else:
                    j = int(rng.integers(0, seen))
                    if j < self.candidate_cap:
                        candidates[j] = row.copy()
        if not candidates:
            raise ValueError("PatchCore received no normal training patch features")
        x = np.asarray(candidates, dtype=np.float32)
        k = min(self.coreset_size, len(x))
        # Greedy k-centre selection. Kept intentionally small for 8 GB systems.
        rng = np.random.default_rng(self.seed)
        centroid = x.mean(axis=0, keepdims=True)
        first = int(np.argmax(((x - centroid) ** 2).sum(axis=1)))
        chosen = [first]
        min_dist = ((x - x[first]) ** 2).sum(axis=1)
        for _ in range(1, k):
            idx = int(np.argmax(min_dist))
            chosen.append(idx)
            dist = ((x - x[idx]) ** 2).sum(axis=1)
            min_dist = np.minimum(min_dist, dist)
        self.memory_bank = x[chosen]
        self.nn = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean", n_jobs=1)
        self.nn.fit(self.memory_bank)
        return self

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images.to(self.device))
        projected = self._project(feats)
        b, d, h, w = projected.shape
        maps = []
        for i in range(b):
            query = projected[i].permute(1, 2, 0).reshape(-1, d).cpu().numpy()
            dist, _ = self.nn.kneighbors(query, return_distance=True)
            score = torch.from_numpy(dist[:, 0].astype(np.float32)).to(images.device).reshape(1, 1, h, w)
            maps.append(F.interpolate(score, size=images.shape[-2:], mode="bilinear", align_corners=False)[0, 0])
        return torch.stack(maps, dim=0)

    def save(self, path: str | Path):
        torch.save({"projection": self.projection.cpu(), "memory_bank": self.memory_bank,
                    "projection_dim": self.projection_dim, "seed": self.seed}, path)


class GlobalGaussianBaseline:
    """Image-level baseline: Gaussian/Mahalanobis score on globally pooled pretrained features."""
    def __init__(self, backbone, device: torch.device, reg: float = 0.01):
        self.backbone, self.device, self.reg = backbone, device, reg
        self.mean = self.chol = None

    def fit(self, loader):
        vectors = []
        with torch.no_grad():
            for feats in _feature_batches(self.backbone, loader, self.device):
                vectors.append(feats.mean(dim=(2, 3)).cpu().numpy())
        x = np.concatenate(vectors, axis=0).astype(np.float64)
        self.mean_np = x.mean(axis=0)
        cov = np.cov(x, rowvar=False) + self.reg * np.eye(x.shape[1])
        self.mean = torch.tensor(self.mean_np, dtype=torch.float32, device=self.device)
        self.chol = torch.tensor(np.linalg.cholesky(cov + 1e-6*np.eye(cov.shape[0])), dtype=torch.float32, device=self.device)
        return self

    @torch.no_grad()
    def predict_image(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images.to(self.device)).mean(dim=(2, 3))
        delta = (feats - self.mean).unsqueeze(-1)
        white = torch.linalg.solve_triangular(self.chol.expand(len(feats), -1, -1), delta, upper=False)
        return white.square().sum(dim=(1, 2))

    def save(self, path: str | Path):
        torch.save({"mean": self.mean.cpu(), "chol": self.chol.cpu()}, path)

"""Shared graph architecture and scoring for training and video inference."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling


def knn_edges(pos, k=6):
    """PyG source-to-target KNN edges, without the torch-cluster extension."""
    count = len(pos)
    if count < 2:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    k = min(k, count - 1)
    distances = torch.cdist(pos, pos)
    distances.fill_diagonal_(float("inf"))
    neighbors = distances.topk(k, largest=False, dim=1).indices
    targets = torch.arange(count, device=pos.device).repeat_interleave(k)
    return torch.stack([neighbors.reshape(-1), targets])


def normalize_features(x):
    """Match the original per-graph feature normalization; requires >=2 nodes."""
    if len(x) < 2:
        raise ValueError("At least two nodes are required for graph normalization.")
    x = x.float()
    return (x - x.mean(dim=0, keepdim=True)) / x.std(
        dim=0, keepdim=True).clamp_min(1e-6)


class GEncoder(nn.Module):
    def __init__(self, in_dim, hid=256, z=128):
        super().__init__()
        self.g1 = GCNConv(in_dim, hid)
        self.g2 = GCNConv(hid, z)

    def forward(self, x, ei):
        return self.g2(F.relu(self.g1(x, ei)), ei)


class VGAE(nn.Module):
    def __init__(self, in_dim, hid=256, z=128):
        super().__init__()
        self.mu = GEncoder(in_dim, hid, z)
        self.lv = GEncoder(in_dim, hid, z)
        self.dec = nn.Sequential(nn.Linear(z, hid), nn.ReLU(), nn.Linear(hid, in_dim))

    def forward(self, x, ei):
        mu = self.mu(x, ei)
        logv = self.lv(x, ei)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        return z, self.dec(z), mu, logv


def vgae_loss(x, xrec, mu, logv, ei, z):
    xrec = torch.nan_to_num(xrec)
    mu = torch.nan_to_num(mu)
    logv = torch.clamp(torch.nan_to_num(logv), min=-10.0, max=10.0)
    feat = F.mse_loss(xrec, x)
    edge = torch.tensor(0.0, device=x.device)
    if ei.numel() > 0:
        neg = negative_sampling(ei, num_nodes=z.size(0), num_neg_samples=ei.size(1))
        pos_log = (z[ei[0]] * z[ei[1]]).sum(dim=1)
        neg_log = (z[neg[0]] * z[neg[1]]).sum(dim=1)
        logits = torch.cat([pos_log, neg_log])
        target = torch.cat([torch.ones_like(pos_log), torch.zeros_like(neg_log)])
        edge = F.binary_cross_entropy_with_logits(torch.nan_to_num(logits), target)
    kl = -0.5 * torch.mean(1 + logv - mu.pow(2) - torch.exp(logv))
    return feat + 0.1 * edge + 0.01 * kl


@torch.no_grad()
def node_scores(model, x, edge_index, samples=1):
    """Original reconstruction + edge-dissimilarity score; larger means anomalous.

    The original VGAE samples its latent state during evaluation too. Optional
    repeated draws average that score; calibration must use the same setting.
    """
    if samples < 1:
        raise ValueError("samples must be positive")
    scores = []
    src, dst = edge_index
    deg = torch.zeros(len(x), device=x.device).scatter_add_(
        0, src, torch.ones_like(src, dtype=x.dtype))
    for _ in range(samples):
        z, xrec, _, _ = model(x, edge_index)
        err = ((x - xrec) ** 2).sum(dim=1)
        sim = torch.sigmoid((z[src] * z[dst]).sum(dim=1))
        agg = torch.zeros(len(x), device=x.device).scatter_add_(0, src, sim)
        mean_sim = torch.where(deg > 0, agg / deg.clamp_min(1), torch.zeros_like(deg))
        scores.append(err + (1 - mean_sim))
    return torch.stack(scores).mean(dim=0)

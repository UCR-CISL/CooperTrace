# Copyright (c) 2026. Per-modality reliability signals for gated fusion.
"""Per-cell reliability maps of the LiDAR and camera BEV features, for a fuser that weighs the two modalities.

Three signals, computed without labels or learned weights: LiDAR occupancy (share of non-empty cells around a
cell), LiDAR point density (points per cell) and camera confidence (one minus the normalized entropy of the
predicted depth distribution). `BEVFusion` passes them to a fuser whose class sets `needs_reliability = True`.
BEV maps are laid out (B, C, X, Y): x is the first spatial axis.
"""

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

# Channel order of the tensor returned by `reliability_stack`; always three channels.
RELIABILITY_CHANNELS = ('occupancy', 'density', 'cam_conf')
N_RELIABILITY_CHANNELS = len(RELIABILITY_CHANNELS)


def bev_occupancy(pts_feat: torch.Tensor,
                  pool: int = 5,
                  eps: float = 0.0) -> torch.Tensor:
    """Occupancy (B, 1, X, Y) in [0, 1]: share of non-empty cells in a `pool` x `pool` window around each BEV cell.

    pts_feat: (B, C, X, Y) LiDAR BEV feature of the sparse encoder, zero where it has no active voxel. A cell is
    empty when no channel exceeds `eps` in magnitude. `pool` must be odd; 1 disables the averaging."""
    occ = (pts_feat.detach().abs().amax(dim=1, keepdim=True) > eps).to(
        pts_feat.dtype)
    if pool and pool > 1:
        assert pool % 2 == 1, f'pool must be odd, got {pool}'
        occ = F.avg_pool2d(occ, pool, stride=1, padding=pool // 2)
    return occ


def density_bev(points: List[torch.Tensor],
                point_cloud_range: Sequence[float],
                out_shape: Sequence[int],
                ref_count: float = 8.0) -> torch.Tensor:
    """Point density (B, 1, X, Y) in [0, 1]: log1p(points per BEV cell) / log1p(ref_count), clipped at 1.

    points: B clouds (n, 3+) in the frame in which they are voxelized (after augmentation); point_cloud_range:
    [x0, y0, z0, x1, y1, z1] of the BEV grid in meters; out_shape: (X, Y) of the BEV map."""
    x0, y0, _, x1, y1, _ = (float(v) for v in point_cloud_range[:6])
    X, Y = int(out_shape[0]), int(out_shape[1])
    dx, dy = (x1 - x0) / X, (y1 - y0) / Y
    ref = math.log1p(max(float(ref_count), 1e-3))

    out = points[0].new_zeros(len(points), 1, X, Y)
    for b, p in enumerate(points):
        if p.numel() == 0:
            continue
        xi = ((p[:, 0].detach() - x0) / dx).long()
        yi = ((p[:, 1].detach() - y0) / dy).long()
        keep = (xi >= 0) & (xi < X) & (yi >= 0) & (yi < Y)
        if not bool(keep.any()):
            continue
        flat = xi[keep] * Y + yi[keep]
        cnt = torch.bincount(flat, minlength=X * Y).to(out.dtype)
        out[b, 0] = cnt.view(X, Y)
    return (torch.log1p(out) / ref).clamp_(0.0, 1.0)


def depth_softmax_entropy(depth: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Entropy (B,) of the predicted depth distributions, averaged per sample and divided by log(D): 1 = uniform.

    depth: (B * N, D, fH, fW) softmax over the D depth bins for the N cameras of each of the B samples."""
    d = depth.detach()
    D = d.shape[1]
    h = -(d.clamp_min(1e-8) * d.clamp_min(1e-8).log()).sum(dim=1)
    h = h.mean(dim=(1, 2)) / math.log(max(D, 2))
    return h.view(batch_size, -1).mean(dim=1)


def build_reliability(
    pts_feat: torch.Tensor,
    points: Optional[List[torch.Tensor]] = None,
    point_cloud_range: Optional[Sequence[float]] = None,
    cam_entropy: Optional[torch.Tensor] = None,
    occ_pool: int = 5,
    ref_count: float = 8.0,
) -> Dict[str, torch.Tensor]:
    """Dict of the available signals, all detached, for the LiDAR BEV feature pts_feat (B, C, X, Y).

    'occupancy' is always present, 'density' if `points` and `point_cloud_range` are given, 'cam_entropy' (B,)
    if `cam_entropy` is given."""
    rel: Dict[str, torch.Tensor] = {
        'occupancy': bev_occupancy(pts_feat, pool=occ_pool)
    }
    if points is not None and point_cloud_range is not None:
        rel['density'] = density_bev(points, point_cloud_range,
                                     pts_feat.shape[-2:], ref_count=ref_count)
    if cam_entropy is not None:
        rel['cam_entropy'] = cam_entropy.detach().to(pts_feat.dtype)
    return rel


def reliability_stack(rel: Optional[Dict[str, torch.Tensor]],
                      pts_feat: torch.Tensor,
                      occ_pool: int = 5) -> torch.Tensor:
    """Stack the signals into (B, 3, X, Y) in RELIABILITY_CHANNELS order, detached, at the size of `pts_feat`.

    Missing entries are replaced: occupancy is computed from `pts_feat`, density by the occupancy map, and the
    camera confidence (1 - entropy, one value per sample) by the constant 0.5."""
    if rel is None:
        rel = {}
    occ = rel.get('occupancy')
    if occ is None:
        occ = bev_occupancy(pts_feat, pool=occ_pool)
    occ = occ.detach().to(pts_feat.dtype)
    if occ.shape[-2:] != pts_feat.shape[-2:]:
        occ = F.interpolate(occ, size=pts_feat.shape[-2:], mode='nearest')

    dens = rel.get('density')
    if dens is None:
        dens = occ
    else:
        dens = dens.detach().to(pts_feat.dtype)
        if dens.shape[-2:] != pts_feat.shape[-2:]:
            dens = F.interpolate(dens, size=pts_feat.shape[-2:],
                                 mode='nearest')

    ent = rel.get('cam_entropy')
    if ent is None:
        cam_conf = torch.full_like(occ, 0.5)
    else:
        ent = ent.detach().to(pts_feat.dtype).view(-1, 1, 1, 1)
        if ent.shape[0] != occ.shape[0]:  # batch sizes differ: use the mean over all samples
            ent = ent.mean().view(1, 1, 1, 1).expand(occ.shape[0], 1, 1, 1)
        cam_conf = (1.0 - ent).clamp(0.0, 1.0).expand_as(occ)

    return torch.cat([occ, dens, cam_conf], dim=1)


def lidar_reliability(stack: torch.Tensor, use_density: bool) -> torch.Tensor:
    """LiDAR reliability (B, 1, X, Y) from a stack: the density channel if `use_density`, else the occupancy."""
    return stack[:, 1:2] if use_density else stack[:, 0:1]

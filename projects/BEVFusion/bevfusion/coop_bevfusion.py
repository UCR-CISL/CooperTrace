"""Cooperative BEVFusion detectors for several connected vehicles (agents).

`CoopBEVFusion` (LiDAR) and `CoopBEVFusionLidarCam` (LiDAR + camera) encode the sensors of every agent into a BEV
feature, bring the partner features into the ego frame, fuse them across agents by attention and run the detection
head on the fused BEV. Also here: the data preprocessor for multi-agent batches and the simulation of the
communication channel between agents (`apply_exchange`).
"""

from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample

from .bevfusion import BEVFusion
from .sttf import STTF


def _exchange_one(part, mode, keep):
    """Apply one channel transform (`mode`) to the partner features `part` (B, n, C, H, W).

    Returns the transformed tensor and its payload size as a fraction of the dense float32 feature."""
    if mode == 'fp16':
        # half precision: cast to float16 and back
        return part.half().float(), 0.5
    if mode == 'int8':
        # 8-bit quantization with one symmetric scale per agent and channel
        amax = part.abs().amax(dim=(3, 4), keepdim=True).clamp_min(1e-8)
        scale = amax / 127.0
        q = torch.round(part / scale).clamp(-127, 127) * scale
        # straight-through estimator: the value of q with the gradient of the identity
        return part + (q - part).detach(), 0.25
    if mode == 'ds2':
        # 2x down-sampling: 2x2 average pooling, then nearest-neighbor up-sampling back to (H, W)
        b, n, c, h, w = part.shape
        flat = part.reshape(b * n, c, h, w)
        flat = torch.nn.functional.avg_pool2d(flat, 2, ceil_mode=True)
        flat = torch.nn.functional.interpolate(flat, size=(h, w), mode='nearest')
        return flat.reshape(b, n, c, h, w), 0.25
    if mode == 'topk':
        # keep the `keep` fraction of cells with the largest channel L2 norm, zero the others
        keep = float(keep if keep is not None else 0.2)
        b, n, c, h, w = part.shape
        norm = part.norm(dim=2).reshape(b, n, h * w)      # (B, n, HW)
        k = max(1, int(round(keep * h * w)))
        thr = norm.topk(k, dim=-1).values[..., -1:]       # k-th largest
        sel = (norm >= thr).reshape(b, n, 1, h, w).to(part.dtype)
        # payload: the kept cells plus a mask of 1 bit per cell
        return part * sel, keep + 1.0 / (32.0 * c)
    raise ValueError(f'unknown exchange mode {mode}')


def apply_exchange(bev_features, final_mask, cfg):
    """Simulate the communication channel: transform the features that the partners (slots 1.. of dim 1) transmit.
    bev_features (B, max_cav, C, H, W), slot 0 = ego (never changed); final_mask (B, max_cav); cfg = dict(mode, keep).
    Returns (features, stats), where stats['fraction'] is the payload relative to the dense float32 feature."""
    # mode: fp16 / int8 / ds2 / topk / demand, or several joined by '+' (applied left to right)
    mode = cfg.get('mode', 'none')
    if mode in (None, 'none') or bev_features.shape[1] < 2:
        return bev_features, dict(mode='none', fraction=1.0)
    modes = [m for m in str(mode).split('+') if m]
    keep = cfg.get('keep')   # fraction of BEV cells sent by 'topk' / 'demand' (0.2 if None)
    c_ = int(bev_features.shape[2])
    # payload fraction, computed from the settings alone (not measured on the data)
    frac, mask_bits = 1.0, 0.0
    for m in modes:
        if m in ('topk', 'demand'):
            frac *= float(keep if keep is not None else 0.2)
            mask_bits = 1.0 / (32.0 * c_)   # mask of the sent cells: 1 bit per cell
            if m == 'demand':
                mask_bits += 1.0 / (256.0 * c_)   # the ego's request map: 1 byte per 8x8 cells
        elif m in ('fp16',):
            frac *= 0.5
        elif m in ('int8', 'ds2'):
            frac *= 0.25
        else:
            raise ValueError(f'unknown exchange mode {m}')
    stats = dict(mode=mode, fraction=frac + mask_bits, keep=keep)
    x = bev_features.clone()
    part = x[:, 1:]                                  # (B, max_cav-1, C, H, W)
    m = final_mask[:, 1:]
    if not bool(m.any()):
        return bev_features, stats                   # no valid partner in the batch
    for mm in modes:
        if mm == 'demand':
            part = _demand_select(x[:, 0], part, keep)
            continue
        part, _ = _exchange_one(part, mm, keep)
    x[:, 1:] = part
    return x, stats


def _demand_select(ego, part, keep):
    """'demand' mode: each partner sends the `keep` fraction of its cells with the largest norm * (1 - ego coverage).
    ego (B, C, H, W), part (B, n, C, H, W). Coverage = channel L2 norm of the ego feature, averaged over 8x8 cells and
    divided by its maximum (the request map the ego would broadcast). Cells that are not sent are set to zero."""
    keep = float(keep if keep is not None else 0.2)
    b, n, c, h, w = part.shape
    k = max(1, int(round(keep * h * w)))
    F = torch.nn.functional
    cov = ego.detach().float().norm(dim=1, keepdim=True)         # (B, 1, H, W)
    cov = F.avg_pool2d(cov, 8, ceil_mode=True)
    cov = F.interpolate(cov, size=(h, w), mode='nearest')
    cov = cov / cov.flatten(1).amax(1).clamp_min(1e-6).view(-1, 1, 1, 1)
    demand = (1.0 - cov).unsqueeze(1).to(part.dtype)              # (B, 1, 1, H, W)
    score = (part.norm(dim=2, keepdim=True) * demand).reshape(b, n, h * w)
    thr = score.topk(k, dim=-1).values[..., -1:]
    sel = ((score >= thr) & (score > 0)).reshape(b, n, 1, h, w).to(part.dtype)
    return part * sel


def regroup(dense_feature, record_len, max_len):
    """Split stacked agent features (sum_agents, C, H, W) by sample and zero-pad them to (B, max_len, C, H, W).

    record_len: number of agents of each sample (length B). Also returns the (B, max_len) bool mask of filled slots."""
    B = len(record_len)
    C, H, W = dense_feature.shape[1:]
    device = dense_feature.device
    dtype = dense_feature.dtype

    # cum_sum[b]: index of the first agent of sample b in dense_feature
    cum_sum = [0]
    for l in record_len:
        cum_sum.append(cum_sum[-1] + l)

    regroup_features = torch.zeros(
        B, max_len, C, H, W, device=device, dtype=dtype)
    mask = torch.zeros(B, max_len, device=device, dtype=torch.bool)

    for b in range(B):
        start = cum_sum[b]
        end = cum_sum[b + 1]
        n = end - start
        n_use = min(n, max_len)
        # never read past the end of dense_feature
        n_avail = dense_feature.shape[0] - start
        n_use = min(n_use, max(n_avail, 0))
        if n_use > 0:
            regroup_features[b, :n_use] = dense_feature[start:start + n_use]
            mask[b, :n_use] = True

    return regroup_features, mask


@MODELS.register_module()
class CoopDet3DDataPreprocessor(Det3DDataPreprocessor):
    """Det3DDataPreprocessor for multi-agent batches.

    Partner data (`coop_points`, `coop_camera_data`) is carried in the metainfo of every data sample instead of in
    `inputs`, so that batch collation leaves the per-agent lists intact. This class moves the `coop_points` tensors
    to the device of the ego points; partner images stay NumPy arrays and are converted inside the detector.
    """

    def simple_process(self, data, training=False):
        """Run the parent preprocessing and move every sample's `coop_points` to the device of the ego points."""
        result = super().simple_process(data, training)

        device = result['inputs']['points'][0].device
        for ds in result['data_samples']:
            if hasattr(ds, 'metainfo') and 'coop_points' in ds.metainfo:
                coop_pts_gpu = [
                    pts.to(device) for pts in ds.metainfo['coop_points']
                ]
                ds.set_metainfo({'coop_points': coop_pts_gpu})

        return result


@MODELS.register_module()
class CoopBEVFusion(BEVFusion):
    """Cooperative LiDAR detector: BEVFusion with fusion of BEV features across agents.

    The partner point clouds must already be in the ego frame (transformed during data loading), so the BEV features
    of all agents are aligned without warping. Every agent goes through the shared sparse encoder, backbone and
    neck; the per-agent features (B, max_cav, C, H, W) are fused by cross-agent attention into one (B, C, H, W) map
    for the detection head.

    Args:
        coop_fusion: Config of the cross-agent fusion module (`SwapFusionEncoder`); None keeps the ego feature only.
        exchange_cfg: Simulated channel, dict(mode, keep, train), see `apply_exchange`; in training only if train=True.
        max_cav: Maximum number of agents per sample, including the ego.
        fusion_channels: If > 0, 1x1 convolutions reduce the neck output to this width for fusion and restore it after.
        freeze_trunk: Freeze the per-agent encoder (up to the neck and the channel reduction) and keep it in eval mode.
        delay_embed: Largest delay in frames; if > 0, a learned embedding of each agent's delay is added to its feature.
        **kwargs: Passed to `BEVFusion` (data preprocessor, encoders, backbone, neck, detection head).
    """

    def __init__(
        self,
        coop_fusion: Optional[dict] = None,
        exchange_cfg: Optional[dict] = None,
        max_cav: int = 5,
        fusion_channels: int = 0,
        freeze_trunk: bool = False,
        delay_embed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.max_cav = max_cav
        self.freeze_trunk = freeze_trunk
        # one embedding per delay of 0 .. delay_embed frames, zero-initialized (no effect at first)
        self.delay_embed_frames = int(delay_embed)
        self.delay_embed = None
        if self.delay_embed_frames > 0 and coop_fusion is not None:
            self.delay_embed = nn.Embedding(self.delay_embed_frames + 1, int(coop_fusion.get('channels', 256)))
            nn.init.zeros_(self.delay_embed.weight)

        # channel simulation settings; evaluation tools may also set them on the built model
        self.exchange_cfg = exchange_cfg
        if coop_fusion is not None:
            self.coop_fusion = MODELS.build(coop_fusion)
        else:
            self.coop_fusion = None

        # optional 1x1 convolutions around the fusion: neck width -> fusion_channels -> neck width
        if fusion_channels and coop_fusion is not None:
            # the neck concatenates its outputs, so its width is the sum of out_channels
            neck_out = sum(self.pts_neck.out_channels) if hasattr(
                self.pts_neck, 'out_channels') else 512
            if fusion_channels < neck_out:
                self.compress = nn.Conv2d(
                    neck_out, fusion_channels, kernel_size=1)
                self.expand = nn.Conv2d(
                    fusion_channels, neck_out, kernel_size=1)
                # init: compress copies the first fusion_channels channels, expand puts them back
                nn.init.zeros_(self.compress.weight)
                nn.init.zeros_(self.compress.bias)
                nn.init.zeros_(self.expand.weight)
                nn.init.zeros_(self.expand.bias)
                with torch.no_grad():
                    for i in range(fusion_channels):
                        self.compress.weight[i, i, 0, 0] = 1.0
                        self.expand.weight[i, i, 0, 0] = 1.0
            else:
                self.compress = None
                self.expand = None
        else:
            self.compress = None
            self.expand = None

        if self.freeze_trunk:
            n_p = 0
            for m in self._trunk_modules():
                for p in m.parameters():
                    p.requires_grad_(False)
                    n_p += 1
            print(f'[CoopBEVFusion] freeze_trunk=True: per-agent trunk '
                  f'(sparse encoder + backbone + neck + compress, {n_p} '
                  f'params) frozen + no_grad; SwapFusion/expand/head keep '
                  f'gradients', flush=True)

    def _trunk_modules(self):
        """Modules that `freeze_trunk` freezes: the per-agent encoder (not the fusion module, expansion or head)."""
        mods = [self.pts_voxel_encoder, self.pts_middle_encoder,
                self.pts_backbone, self.pts_neck]
        if self.compress is not None:
            mods.append(self.compress)
        return [m for m in mods if m is not None]

    def train(self, mode=True):
        """Set the mode; with `freeze_trunk` the per-agent encoder stays in eval mode (fixed BatchNorm statistics)."""
        super().train(mode)
        if mode and self.freeze_trunk:
            for m in self._trunk_modules():
                m.eval()
        return self

    def _encode_agents(self, all_points):
        """Encode a flat list of point clouds, one per agent: sparse encoder -> backbone -> neck -> channel reduction.

        Returns (sum_agents, C, H, W) BEV features; C is fusion_channels if the reduction is configured."""
        all_bev = self.extract_pts_feat({'points': all_points})
        all_bev = self.pts_backbone(all_bev)
        all_bev = self.pts_neck(all_bev)
        # the neck returns a list; its first entry is the concatenated feature
        all_bev = all_bev[0]

        if self.compress is not None:
            all_bev = self.compress(all_bev)
        if not self.training:
            # size of the feature one agent transmits, kept for communication-cost statistics
            c, h, w = (int(v) for v in all_bev.shape[1:])
            self.payload_stats = dict(
                shape=(c, h, w), elements=c * h * w,
                bytes_fp32=c * h * w * 4, bytes_fp16=c * h * w * 2,
                bytes_int8=c * h * w, dtype=str(all_bev.dtype))
        return all_bev

    def extract_feat(
        self,
        batch_inputs_dict,
        batch_input_metas,
        **kwargs,
    ):
        """Encode every agent, fuse across agents and return [fused BEV feature (B, C, H, W)] for the detection head.
        batch_inputs_dict['points']: ego point clouds. The metas hold `coop_points` (partner clouds in the ego frame),
        `coop_mask` (max_cav,) bool and, for the delay embedding, `coop_delay` (max_cav,) in frames."""
        B = len(batch_input_metas)

        # flat list over the batch: per sample the ego, then its partners (all in the ego frame)
        all_points = []
        record_len = []   # number of agents of each sample

        for b in range(B):
            all_points.append(batch_inputs_dict['points'][b])
            n_agents = 1

            coop_pts = batch_input_metas[b].get('coop_points', [])
            for cp in coop_pts:
                if n_agents >= self.max_cav:
                    break
                # an empty tensor is an unused partner slot or a partner without points
                if cp.numel() > 0:
                    all_points.append(cp)
                    n_agents += 1

            record_len.append(n_agents)

        # a frozen encoder runs without an autograd graph, which saves memory
        if self.freeze_trunk:
            with torch.no_grad():
                all_bev = self._encode_agents(all_points)
        else:
            all_bev = self._encode_agents(all_points)

        # zero-pad to (B, max_cav, C, H, W); masks (B, max_cav) marks the filled slots
        bev_features, masks = regroup(all_bev, record_len, self.max_cav)

        # an agent is valid if its slot is filled and the dataset marks it valid in `coop_mask`
        coop_masks = []
        for b in range(B):
            meta = batch_input_metas[b]
            coop_mask = meta.get(
                'coop_mask',
                torch.zeros(self.max_cav, dtype=torch.bool).numpy())
            coop_masks.append(torch.tensor(coop_mask, dtype=torch.bool))

        mask_batch = torch.stack(coop_masks).to(bev_features.device)
        final_mask = masks & mask_batch

        # simulated channel: always in eval mode, in training mode only with exchange_cfg['train']
        if getattr(self, 'exchange_cfg', None) and (
                not self.training or self.exchange_cfg.get('train', False)):
            bev_features, self.exchange_stats = apply_exchange(
                bev_features, final_mask, self.exchange_cfg)

        # delay embedding (B, max_cav, C), zero for invalid slots, added at every BEV cell
        if self.delay_embed_frames > 0 and self.coop_fusion is not None:
            dl = torch.stack([torch.as_tensor(np.asarray(m.get('coop_delay', np.zeros(self.max_cav)), dtype=np.int64))
                              for m in batch_input_metas]).to(bev_features.device)
            dl = dl.clamp(0, self.delay_embed_frames)
            emb = self.delay_embed(dl) * final_mask.unsqueeze(-1).to(bev_features.dtype)
            bev_features = bev_features + emb[:, :, :, None, None]
        if self.coop_fusion is not None:
            # cross-agent fusion -> (B, C, H, W)
            x = self.coop_fusion(bev_features, final_mask)
        else:
            # no fusion module: use the ego feature
            x = bev_features[:, 0]

        if self.expand is not None:
            x = self.expand(x)

        return [x]

    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Detect on the fused BEV feature; the predicted boxes (ego frame) are added to the data samples."""
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        if self.with_bbox_head:
            outputs = self.bbox_head.predict(feats, batch_input_metas)

        res = self.add_pred_to_datasample(batch_data_samples, outputs)
        return res

    def loss(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """Losses of the detection head on the fused BEV feature, as a dict."""
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        losses = dict()
        if self.with_bbox_head:
            bbox_loss = self.bbox_head.loss(feats, batch_data_samples)
        losses.update(bbox_loss)

        return losses


@MODELS.register_module()
class CoopBEVFusionLidarCam(BEVFusion):
    """Cooperative LiDAR + camera detector.

    Partner point clouds arrive in each partner's own frame, with the partner-to-ego transforms in the metainfo.
    The LiDAR BEV of every agent is computed from its points transformed into the ego frame; the camera BEV is
    computed in the agent's own frame, warped into the ego frame (STTF) and fused with that agent's LiDAR BEV.
    Backbone and neck then run per agent and the features are fused across agents as in `CoopBEVFusion`.

    Args:
        sttf: BEV warp config dict(discrete_ratio, downsample_rate); their product is the BEV cell size in meters.
        coop_fusion: Config of the cross-agent fusion module (`SwapFusionEncoder`); None keeps the ego feature only.
        exchange_cfg: Simulated channel, dict(mode, keep, train), see `apply_exchange`; in training only if train=True.
        max_cav: Maximum number of agents per sample, including the ego.
        fusion_channels: If > 0, 1x1 convolutions reduce the neck output to this width for fusion and restore it after.
        **kwargs: Arguments of `BEVFusion` (data preprocessor, sub-module configs and its own `freeze_trunk`).
    """

    def __init__(
        self,
        sttf: Optional[dict] = None,
        coop_fusion: Optional[dict] = None,
        exchange_cfg: Optional[dict] = None,
        max_cav: int = 5,
        fusion_channels: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.max_cav = max_cav

        # warps the camera BEV of a partner into the ego frame (no warp if not configured)
        if sttf is not None:
            self.sttf = STTF(**sttf)
        else:
            self.sttf = None

        # channel simulation settings; evaluation tools may also set them on the built model
        self.exchange_cfg = exchange_cfg
        if coop_fusion is not None:
            self.coop_fusion = MODELS.build(coop_fusion)
        else:
            self.coop_fusion = None

        # optional 1x1 convolutions around the fusion: neck width -> fusion_channels -> neck width
        if fusion_channels and coop_fusion is not None:
            # the neck concatenates its outputs, so its width is the sum of out_channels
            neck_out = sum(self.pts_neck.out_channels) if hasattr(
                self.pts_neck, 'out_channels') else 512
            if fusion_channels < neck_out:
                self.compress = nn.Conv2d(
                    neck_out, fusion_channels, kernel_size=1)
                self.expand = nn.Conv2d(
                    fusion_channels, neck_out, kernel_size=1)
            else:
                self.compress = None
                self.expand = None
        else:
            self.compress = None
            self.expand = None

    def _normalize_imgs(self, imgs_tensor):
        """Normalize partner images (num_images, C, H_img, W_img), values in [0, 255], with the mean and std that the
        data preprocessor applies to the ego images."""
        mean = self.data_preprocessor.mean
        std = self.data_preprocessor.std
        # the buffers are (C, 1, 1) and broadcast over the images; a 1-D value is reshaped first
        if mean.dim() == 1:
            mean = mean.view(1, -1, 1, 1)
            std = std.view(1, -1, 1, 1)
        return (imgs_tensor - mean.to(imgs_tensor.device)) / std.to(
            imgs_tensor.device)

    def _extract_all_cam_feat(self, all_points, cam_data_list):
        """Camera BEV of every agent that has camera data, in that agent's own frame; these agents run as one batch.
        all_points: per-agent point clouds (own frame); cam_data_list: per-agent dict (images, calibration) or None.
        Returns a per-agent list of (1, C, H, W) camera BEV tensors, None where there is no camera data."""
        cam_indices = []
        cam_imgs_batch = []
        cam_points_batch = []
        cam_lidar2image_batch = []
        cam_intrinsics_batch = []
        cam_camera2lidar_batch = []
        cam_img_aug_batch = []
        cam_lidar_aug_batch = []
        cam_metas_batch = []

        for idx, cam_data in enumerate(cam_data_list):
            if cam_data is None:
                continue

            imgs = cam_data['imgs']  # N_img camera views, each an (H_img, W_img, 3) array
            n_views = len(imgs)

            img_array = np.stack(imgs, axis=0)  # (N_img, H_img, W_img, 3)
            img_tensor = torch.from_numpy(img_array).float()
            img_tensor = img_tensor.permute(0, 3, 1, 2)  # (N_img, 3, H_img, W_img)
            img_tensor = img_tensor.unsqueeze(0)  # (1, N_img, 3, H_img, W_img)

            device = all_points[idx].device
            img_tensor = img_tensor.to(device)

            B_img, N_img, C_img, H_img, W_img = img_tensor.shape
            img_flat = img_tensor.view(B_img * N_img, C_img, H_img, W_img)
            img_flat = self._normalize_imgs(img_flat)
            img_tensor = img_flat.view(B_img, N_img, C_img, H_img, W_img)

            # calibration matrices as (1, N_img, 4, 4) tensors
            lidar2img = torch.from_numpy(
                cam_data['lidar2img']).float().unsqueeze(0).to(device)
            cam2img = torch.from_numpy(
                cam_data['cam2img']).float().unsqueeze(0).to(device)
            cam2lidar = torch.from_numpy(
                cam_data['cam2lidar']).float().unsqueeze(0).to(device)

            # image augmentation matrix of every view -> (1, N_img, 4, 4)
            img_aug = np.stack(cam_data['img_aug_matrix'], axis=0)
            img_aug = torch.from_numpy(img_aug).float().unsqueeze(0).to(
                device)

            # LiDAR augmentation matrix of the agent (the loader provides the identity) -> (1, 4, 4)
            lidar_aug = torch.from_numpy(
                cam_data['lidar_aug_matrix']).float().unsqueeze(0).to(
                    device)

            cam_indices.append(idx)
            cam_imgs_batch.append(img_tensor)
            cam_points_batch.append([all_points[idx]])
            cam_lidar2image_batch.append(lidar2img)
            cam_intrinsics_batch.append(cam2img)
            cam_camera2lidar_batch.append(cam2lidar)
            cam_img_aug_batch.append(img_aug)
            cam_lidar_aug_batch.append(lidar_aug)
            cam_metas_batch.append({})

        results = [None] * len(cam_data_list)
        if not cam_indices:
            return results

        # one batch over all agents with cameras (same number of views and image size required)
        batch_imgs = torch.cat(cam_imgs_batch, dim=0)
        batch_lidar2image = torch.cat(cam_lidar2image_batch, dim=0)
        batch_intrinsics = torch.cat(cam_intrinsics_batch, dim=0)
        batch_cam2lidar = torch.cat(cam_camera2lidar_batch, dim=0)
        batch_img_aug = torch.cat(cam_img_aug_batch, dim=0)
        batch_lidar_aug = torch.cat(cam_lidar_aug_batch, dim=0)

        # own-frame point clouds of these agents: the depth input of the view transform
        batch_points = []
        for pts_list in cam_points_batch:
            batch_points.extend(pts_list)

        batch_metas = cam_metas_batch

        # image backbone -> image neck -> view transform
        cam_bev = self.extract_img_feat(
            batch_imgs,
            deepcopy(batch_points),
            batch_lidar2image,
            batch_intrinsics,
            batch_cam2lidar,
            batch_img_aug,
            batch_lidar_aug,
            batch_metas,
        )
        # cam_bev: (number of agents with cameras, C, H, W)

        for i, idx in enumerate(cam_indices):
            results[idx] = cam_bev[i:i + 1]  # (1, C, H, W)

        return results

    @staticmethod
    def _transform_points_to_ego(points, T):
        """Transform a point cloud from an agent's own frame to the ego frame.

        points (P, 3+) with xyz in the first three columns; T (4, 4) agent-to-ego transform. Returns a new tensor."""
        pts_ego = points.clone()
        pts_3d = points[:, :3]
        ones = torch.ones(
            pts_3d.shape[0], 1, device=points.device,
            dtype=points.dtype)
        pts_homo = torch.cat([pts_3d, ones], dim=1)  # homogeneous (P, 4)
        pts_ego[:, :3] = (T @ pts_homo.T).T[:, :3]
        return pts_ego

    def extract_feat(
        self,
        batch_inputs_dict,
        batch_input_metas,
        **kwargs,
    ):
        """Encode every agent (LiDAR in the ego frame, camera BEV warped into it), fuse across agents and return
        [fused BEV feature (B, C, H, W)]. The metas hold `coop_points` (partner clouds, own frame), `coop_camera_data`,
        `transformation_matrix` (max_cav, 4, 4) agent-to-ego with slot 0 = ego, and `coop_mask` (max_cav,) bool."""
        B = len(batch_input_metas)

        # 1. Collect the point clouds in flat lists: for every sample the ego, then its partners
        all_points_ego = []   # ego frame, input of the LiDAR branch
        all_points_own = []   # each agent's own frame, depth input of the camera branch
        agent_cam_data = []   # per agent: camera dict, {'is_ego': True} for the ego, or None
        agent_t_mat = []      # per agent: (4, 4) NumPy agent-to-ego transform, None for the ego
        record_len = []       # number of agents of each sample

        for b in range(B):
            ego_pts = batch_inputs_dict['points'][b]
            all_points_ego.append(ego_pts)
            all_points_own.append(ego_pts)
            n_agents = 1

            # the ego images are batched in batch_inputs_dict['imgs'] and are processed in step 3
            ego_cam_data = None
            if 'imgs' in batch_inputs_dict and \
                    batch_inputs_dict['imgs'] is not None:
                ego_cam_data = {'is_ego': True}
            agent_cam_data.append(ego_cam_data)
            agent_t_mat.append(None)  # ego: no warp needed

            coop_pts = batch_input_metas[b].get('coop_points', [])
            coop_cam_b = batch_input_metas[b].get(
                'coop_camera_data', [])
            t_matrix = batch_input_metas[b].get(
                'transformation_matrix', None)

            for i, cp in enumerate(coop_pts):
                if n_agents >= self.max_cav:
                    break
                # an empty tensor is an unused partner slot or a partner without points
                if cp.numel() > 0:
                    all_points_own.append(cp)

                    # partner i of the sample uses slot i + 1 of the transforms (slot 0 is the ego)
                    cav_idx = i + 1
                    if t_matrix is not None and cav_idx < t_matrix.shape[0]:
                        T_np = t_matrix[cav_idx]
                        T = torch.from_numpy(T_np).float().to(cp.device)
                        cp_ego = self._transform_points_to_ego(cp, T)
                        agent_t_mat.append(T_np)
                    else:
                        # no transform available: the points are used as they are
                        cp_ego = cp
                        agent_t_mat.append(None)
                    all_points_ego.append(cp_ego)

                    n_agents += 1
                    c_cam = (coop_cam_b[i]
                             if i < len(coop_cam_b) else None)
                    agent_cam_data.append(c_cam)

            record_len.append(n_agents)

        # 2. LiDAR BEV of every agent from its ego-frame points: (sum_agents, C, H, W)
        lidar_bev = self.extract_pts_feat({'points': all_points_ego})

        # 3. Camera BEV of every agent: partners in their own frame, the ego from the batched images
        cam_data_list = []
        for cam_data in agent_cam_data:
            if cam_data is None:
                cam_data_list.append(None)
            elif cam_data.get('is_ego', False):
                cam_data_list.append(None)  # ego handled separately
            else:
                cam_data_list.append(cam_data)

        cam_bevs = self._extract_all_cam_feat(
            all_points_own, cam_data_list)

        if 'imgs' in batch_inputs_dict and \
                batch_inputs_dict['imgs'] is not None:
            imgs = batch_inputs_dict['imgs'].contiguous()
            lidar2image, camera_intrinsics, camera2lidar = [], [], []
            img_aug_matrix, lidar_aug_matrix = [], []
            for meta in batch_input_metas:
                lidar2image.append(meta['lidar2img'])
                camera_intrinsics.append(meta['cam2img'])
                camera2lidar.append(meta['cam2lidar'])
                img_aug_matrix.append(
                    meta.get('img_aug_matrix', np.eye(4)))
                lidar_aug_matrix.append(
                    meta.get('lidar_aug_matrix', np.eye(4)))

            lidar2image = imgs.new_tensor(np.asarray(lidar2image))
            camera_intrinsics = imgs.new_tensor(
                np.array(camera_intrinsics))
            camera2lidar = imgs.new_tensor(np.asarray(camera2lidar))
            img_aug_matrix = imgs.new_tensor(np.asarray(img_aug_matrix))
            lidar_aug_matrix = imgs.new_tensor(
                np.asarray(lidar_aug_matrix))

            ego_points = [batch_inputs_dict['points'][b]
                          for b in range(B)]

            ego_cam_bev = self.extract_img_feat(
                imgs, deepcopy(ego_points),
                lidar2image, camera_intrinsics,
                camera2lidar, img_aug_matrix,
                lidar_aug_matrix, batch_input_metas)
            # ego_cam_bev: (B, C, H, W), already in the ego frame

            # the ego is the first agent of each sample in the flat per-agent list
            flat_idx = 0
            for b in range(B):
                cam_bevs[flat_idx] = ego_cam_bev[b:b + 1]
                flat_idx += record_len[b]

        # 4. Warp the camera BEV of every partner from its own frame into the ego frame
        if self.sttf is not None:
            for idx in range(len(cam_bevs)):
                if cam_bevs[idx] is not None and \
                        agent_t_mat[idx] is not None:
                    bev = cam_bevs[idx]  # (1, C, H, W)
                    t_np = agent_t_mat[idx]  # (4, 4) numpy
                    t_tensor = torch.from_numpy(t_np).float().to(
                        bev.device)
                    # STTF expects (B, L, C, H, W) and (B, L, 4, 4); here B = L = 1
                    cam_bevs[idx] = self.sttf(
                        bev.unsqueeze(1),
                        t_tensor.unsqueeze(0).unsqueeze(0),
                    ).squeeze(1)  # (1, C, H, W)

        # 5. Fuse camera and LiDAR BEV per agent; an agent without a camera BEV keeps its LiDAR BEV
        fused_list = []
        for idx in range(lidar_bev.shape[0]):
            agent_lidar = lidar_bev[idx:idx + 1]
            if cam_bevs[idx] is not None and \
                    self.fusion_layer is not None:
                agent_cam = cam_bevs[idx]
                fused = self.fusion_layer([agent_cam, agent_lidar])
            else:
                fused = agent_lidar
            fused_list.append(fused)

        # (sum_agents, C, H, W): real agents only, no padded slots yet
        all_fused = torch.cat(fused_list, dim=0)
        if not self.training and not torch.isfinite(all_fused).all():
            # inference: zero non-finite features (seen for an agent with no point inside the grid)
            bad = ~torch.isfinite(all_fused).flatten(1).all(dim=1)
            all_fused = torch.nan_to_num(all_fused, nan=0.0, posinf=0.0, neginf=0.0)
            self.nan_guard_hits = getattr(self, 'nan_guard_hits', 0) + int(bad.sum())

        # 6. Backbone and neck on the real agents only, so BatchNorm never sees zero-padded slots
        all_bev = self.pts_backbone(all_fused)
        all_bev = self.pts_neck(all_bev)
        all_bev = all_bev[0]

        # 7. Channel reduction, padding to (B, max_cav, C, H, W), cross-agent fusion, expansion
        if self.compress is not None:
            all_bev = self.compress(all_bev)
        if not self.training:
            # size of the feature one agent transmits, kept for communication-cost statistics
            c, h, w = (int(v) for v in all_bev.shape[1:])
            self.payload_stats = dict(
                shape=(c, h, w), elements=c * h * w,
                bytes_fp32=c * h * w * 4, bytes_fp16=c * h * w * 2,
                bytes_int8=c * h * w, dtype=str(all_bev.dtype))

        bev_features, masks = regroup(all_bev, record_len, self.max_cav)

        # an agent is valid if its slot is filled and the dataset marks it valid in `coop_mask`
        coop_masks = []
        for b in range(B):
            coop_mask = batch_input_metas[b].get(
                'coop_mask', np.zeros(self.max_cav, dtype=bool))
            coop_masks.append(
                torch.tensor(coop_mask, dtype=torch.bool))
        mask_batch = torch.stack(coop_masks).to(bev_features.device)
        final_mask = masks & mask_batch

        # simulated channel: always in eval mode, in training mode only with exchange_cfg['train']
        if getattr(self, 'exchange_cfg', None) and (
                not self.training or self.exchange_cfg.get('train', False)):
            bev_features, self.exchange_stats = apply_exchange(
                bev_features, final_mask, self.exchange_cfg)

        if self.coop_fusion is not None:
            x = self.coop_fusion(bev_features, final_mask)
        else:
            x = bev_features[:, 0]

        if self.expand is not None:
            x = self.expand(x)

        return [x]

    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Detect on the fused BEV feature; the predicted boxes (ego frame) are added to the data samples."""
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        if self.with_bbox_head:
            outputs = self.bbox_head.predict(feats, batch_input_metas)

        res = self.add_pred_to_datasample(batch_data_samples, outputs)
        return res

    def loss(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """Losses of the detection head on the fused BEV feature, as a dict."""
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        losses = dict()
        if self.with_bbox_head:
            bbox_loss = self.bbox_head.loss(feats, batch_data_samples)
        losses.update(bbox_loss)

        return losses

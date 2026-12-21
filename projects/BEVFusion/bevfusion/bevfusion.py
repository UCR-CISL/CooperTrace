from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from mmengine.utils import is_list_of
from torch import Tensor
from torch.nn import functional as F

from mmdet3d.models import Base3DDetector
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from mmdet3d.utils import OptConfigType, OptMultiConfig, OptSampleList
from .ops import Voxelization
from .reliability import build_reliability


@MODELS.register_module()
class BEVFusion(Base3DDetector):

    def __init__(
        self,
        data_preprocessor: OptConfigType = None,
        pts_voxel_encoder: Optional[dict] = None,
        pts_middle_encoder: Optional[dict] = None,
        fusion_layer: Optional[dict] = None,
        img_backbone: Optional[dict] = None,
        pts_backbone: Optional[dict] = None,
        view_transform: Optional[dict] = None,
        img_neck: Optional[dict] = None,
        pts_neck: Optional[dict] = None,
        bbox_head: Optional[dict] = None,
        init_cfg: OptMultiConfig = None,
        seg_head: Optional[dict] = None,
        reliability_point_cloud_range: Optional[List[float]] = None,
        reliability_cam_entropy: bool = True,
        reliability_ref_count: float = 8.0,
        freeze_trunk: bool = False,
        **kwargs,
    ) -> None:
        """Options added to the upstream detector; the constructor also accepts None for every sub-module config.

        freeze_trunk (bool): freeze the sub-modules built here except the detection head (no gradients, eval mode).
        reliability_point_cloud_range, reliability_cam_entropy, reliability_ref_count: for a fuser that sets
            `needs_reliability = True` (see reliability.py): BEV range for the point density, use of the
            camera depth entropy, and the point count per cell that maps to a density of 1.
        """
        voxelize_cfg = data_preprocessor.pop('voxelize_cfg', None) if data_preprocessor is not None else None
        if data_preprocessor is not None and isinstance(data_preprocessor, dict):
            data_preprocessor = MODELS.build(data_preprocessor)
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        if voxelize_cfg is not None:
            self.voxelize_reduce = voxelize_cfg.pop('voxelize_reduce', True)
            self.pts_voxel_layer = Voxelization(**voxelize_cfg)
        else:
            self.voxelize_reduce = False
            self.pts_voxel_layer = None

        self.pts_voxel_encoder = MODELS.build(
            pts_voxel_encoder) if pts_voxel_encoder is not None else None

        self.img_backbone = MODELS.build(
            img_backbone) if img_backbone is not None else None
        self.img_neck = MODELS.build(
            img_neck) if img_neck is not None else None
        self.view_transform = MODELS.build(
            view_transform) if view_transform is not None else None
        self.pts_middle_encoder = MODELS.build(
            pts_middle_encoder) if pts_middle_encoder is not None else None

        self.fusion_layer = MODELS.build(
            fusion_layer) if fusion_layer is not None else None

        self.pts_backbone = MODELS.build(
            pts_backbone) if pts_backbone is not None else None
        self.pts_neck = MODELS.build(
            pts_neck) if pts_neck is not None else None

        self.bbox_head = MODELS.build(
            bbox_head) if bbox_head is not None else None

        # reliability maps are passed to the fuser only if its class sets `needs_reliability = True`
        self.fusion_needs_reliability = bool(
            getattr(self.fusion_layer, 'needs_reliability', False))
        self.reliability_pcr = None
        self.reliability_ref_count = float(reliability_ref_count)
        if self.fusion_needs_reliability:
            # with a range, the point density per cell is computed in addition to the occupancy
            self.reliability_pcr = reliability_point_cloud_range
            if reliability_cam_entropy and self.view_transform is not None:
                # make the view transform keep the entropy of its depth distribution
                self.view_transform.expose_depth_entropy = True
                self.view_transform.last_depth_entropy = None

        self.init_weights()

        # freeze_trunk: no gradients for the trunk, eval mode (BatchNorm statistics stay fixed)
        self.freeze_trunk = freeze_trunk
        if self.freeze_trunk:
            frozen_p = frozen_b = 0
            names = []
            for name, m in self._trunk_modules_named():
                names.append(name)
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                    frozen_p += 1
                frozen_b += sum(1 for _ in m.buffers())
            train_p = sum(1 for p in self.parameters() if p.requires_grad)
            total_p = sum(1 for _ in self.parameters())
            print(f'[BEVFusion] freeze_trunk=True: trunk = '
                  f'{" + ".join(names)}; FROZEN {frozen_p} param tensors '
                  f'+ {frozen_b} buffers (eval() -> BN running stats also '
                  f'frozen), no_grad in extract_feat. TRAINABLE inside this '
                  f'detector: {train_p} of {total_p} param tensors '
                  f'(bbox_head and anything above it).', flush=True)

    def _trunk_modules_named(self):
        """(name, module) pairs frozen by `freeze_trunk`: encoders, view transform, fuser, BEV backbone and neck."""
        cand = [('pts_voxel_encoder', self.pts_voxel_encoder),
                ('pts_middle_encoder', self.pts_middle_encoder),
                ('img_backbone', self.img_backbone),
                ('img_neck', self.img_neck),
                ('view_transform', self.view_transform),
                ('fusion_layer', self.fusion_layer),
                ('pts_backbone', self.pts_backbone),
                ('pts_neck', self.pts_neck)]
        return [(n, m) for n, m in cand if m is not None]

    def train(self, mode: bool = True):
        """Set the training mode; with `freeze_trunk` the trunk modules stay in eval mode."""
        super().train(mode)
        if mode and getattr(self, 'freeze_trunk', False):
            for _, m in self._trunk_modules_named():
                m.eval()
        return self

    def _forward(self,
                 batch_inputs: Tensor,
                 batch_data_samples: OptSampleList = None):
        """Network forward process.

        Usually includes backbone, neck and head forward without any post-
        processing.
        """
        pass

    def parse_losses(
        self, losses: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Parses the raw outputs (losses) of the network.

        Args:
            losses (dict): Raw output of the network, which usually contain
                losses and other necessary information.

        Returns:
            tuple[Tensor, dict]: There are two elements. The first is the
            loss tensor passed to optim_wrapper which may be a weighted sum
            of all losses, and the second is log_vars which will be sent to
            the logger.
        """
        log_vars = []
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars.append([loss_name, loss_value.mean()])
            elif is_list_of(loss_value, torch.Tensor):
                log_vars.append(
                    [loss_name,
                     sum(_loss.mean() for _loss in loss_value)])
            else:
                raise TypeError(
                    f'{loss_name} is not a tensor or list of tensors')

        loss = sum(value for key, value in log_vars if 'loss' in key)
        log_vars.insert(0, ['loss', loss])
        log_vars = OrderedDict(log_vars)  # type: ignore

        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars  # type: ignore

    def init_weights(self) -> None:
        if self.img_backbone is not None:
            self.img_backbone.init_weights()

    @property
    def with_bbox_head(self):
        """bool: Whether the detector has a box head."""
        return hasattr(self, 'bbox_head') and self.bbox_head is not None

    @property
    def with_seg_head(self):
        """bool: Whether the detector has a segmentation head.
        """
        return hasattr(self, 'seg_head') and self.seg_head is not None

    def extract_img_feat(
        self,
        x,
        points,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W).contiguous()

        x = self.img_backbone(x)
        x = self.img_neck(x)

        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        with torch.autocast(device_type='cuda', dtype=torch.float32):
            x = self.view_transform(
                x,
                points,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                img_metas,
            )
        return x

    def _reliability(self, batch_inputs_dict, pts_feat):
        """Reliability dict for the fuser (see reliability.py) from the LiDAR BEV feature pts_feat (B, C, X, Y),
        the raw points if a range is configured, and the depth entropy kept by the view transform."""
        cam_entropy = None
        if self.view_transform is not None:
            cam_entropy = getattr(self.view_transform, 'last_depth_entropy',
                                  None)
            # clear it so that the value is not used again by a later forward pass
            self.view_transform.last_depth_entropy = None
        points = (batch_inputs_dict.get('points')
                  if self.reliability_pcr is not None else None)
        return build_reliability(
            pts_feat,
            points=points,
            point_cloud_range=self.reliability_pcr,
            cam_entropy=cam_entropy,
            occ_pool=getattr(self.fusion_layer, 'occ_pool', 5),
            ref_count=self.reliability_ref_count)

    def extract_pts_feat(self, batch_inputs_dict) -> torch.Tensor:
        points = batch_inputs_dict['points']
        batch_size = len(points)
        with torch.autocast('cuda', enabled=False):
            points = [point.float() for point in points]
            feats, coords, sizes = self.voxelize(points)
        x = self.pts_middle_encoder(feats, coords, batch_size)
        return x

    @torch.no_grad()
    def voxelize(self, points):
        feats, coords, sizes = [], [], []
        for k, res in enumerate(points):
            ret = self.pts_voxel_layer(res)
            if len(ret) == 3:
                # hard voxelize
                f, c, n = ret
            else:
                assert len(ret) == 2
                f, c = ret
                n = None
            feats.append(f)
            coords.append(F.pad(c, (1, 0), mode='constant', value=k))
            if n is not None:
                sizes.append(n)

        feats = torch.cat(feats, dim=0)
        coords = torch.cat(coords, dim=0)
        if len(sizes) > 0:
            sizes = torch.cat(sizes, dim=0)
            if self.voxelize_reduce:
                feats = feats.sum(
                    dim=1, keepdim=False) / sizes.type_as(feats).view(-1, 1)
                feats = feats.contiguous()

        return feats, coords, sizes

    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Forward of testing.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                'points' keys.

                - points (list[torch.Tensor]): Point cloud of each sample.
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input sample. Each Det3DDataSample usually contain
            'pred_instances_3d'. And the ``pred_instances_3d`` usually
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instances, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bbox_3d (:obj:`BaseInstance3DBoxes`): Prediction of bboxes,
                contains a tensor with shape (num_instances, 7).
        """
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        if self.with_bbox_head:
            outputs = self.bbox_head.predict(feats, batch_input_metas)

        res = self.add_pred_to_datasample(batch_data_samples, outputs)

        return res

    def extract_feat(
        self,
        batch_inputs_dict,
        batch_input_metas,
        **kwargs,
    ):
        # with freeze_trunk the trunk runs under no_grad, so that no graph is built through it
        if getattr(self, 'freeze_trunk', False):
            with torch.no_grad():
                return self._extract_feat_impl(batch_inputs_dict,
                                               batch_input_metas, **kwargs)
        return self._extract_feat_impl(batch_inputs_dict, batch_input_metas,
                                       **kwargs)

    def _extract_feat_impl(
        self,
        batch_inputs_dict,
        batch_input_metas,
        **kwargs,
    ):
        imgs = batch_inputs_dict.get('imgs', None)
        points = batch_inputs_dict.get('points', None)
        features = []
        if imgs is not None:
            imgs = imgs.contiguous()
            lidar2image, camera_intrinsics, camera2lidar = [], [], []
            img_aug_matrix, lidar_aug_matrix = [], []
            for i, meta in enumerate(batch_input_metas):
                lidar2image.append(meta['lidar2img'])
                camera_intrinsics.append(meta['cam2img'])
                camera2lidar.append(meta['cam2lidar'])
                img_aug_matrix.append(meta.get('img_aug_matrix', np.eye(4)))
                lidar_aug_matrix.append(
                    meta.get('lidar_aug_matrix', np.eye(4)))

            lidar2image = imgs.new_tensor(np.asarray(lidar2image))
            camera_intrinsics = imgs.new_tensor(np.array(camera_intrinsics))
            camera2lidar = imgs.new_tensor(np.asarray(camera2lidar))
            img_aug_matrix = imgs.new_tensor(np.asarray(img_aug_matrix))
            lidar_aug_matrix = imgs.new_tensor(np.asarray(lidar_aug_matrix))
            img_feature = self.extract_img_feat(
                imgs,
                deepcopy(points) if points is not None else None,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                batch_input_metas)
            features.append(img_feature)
        if self.pts_middle_encoder is not None and points is not None:
            pts_feature = self.extract_pts_feat(batch_inputs_dict)
            features.append(pts_feature)

        if self.fusion_layer is not None:
            # features = [camera BEV, LiDAR BEV]; reliability maps are computed from the LiDAR one
            if self.fusion_needs_reliability and len(features) == 2:
                x = self.fusion_layer(
                    features,
                    reliability=self._reliability(batch_inputs_dict,
                                                  features[-1]))
            else:
                x = self.fusion_layer(features)
        else:
            assert len(features) == 1, features
            x = features[0]

        if self.pts_backbone is not None:
            x = self.pts_backbone(x)
        if self.pts_neck is not None:
            x = self.pts_neck(x)

        return x

    def loss(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        feats = self.extract_feat(batch_inputs_dict, batch_input_metas)

        losses = dict()
        if self.with_bbox_head:
            bbox_loss = self.bbox_head.loss(feats, batch_data_samples)

        losses.update(bbox_loss)

        # depth loss left by DepthSupLSSTransform during training; other view transforms have none
        depth_loss = getattr(self.view_transform, 'last_depth_loss', None)
        if depth_loss is not None:
            losses['loss_depth'] = depth_loss
            self.view_transform.last_depth_loss = None

        return losses

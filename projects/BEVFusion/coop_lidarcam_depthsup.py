"""Cooperative LiDAR + camera detector with a depth-supervision loss on the camera branch.

Only needed to train the detector: `CoopBEVFusionLidarCamDepthSup` has the same parameters as
`CoopBEVFusionLidarCam` and behaves the same at inference, so its checkpoints load into the parent class.
"""
from typing import Dict, List, Optional

from torch import Tensor

from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from projects.BEVFusion.bevfusion.coop_bevfusion import CoopBEVFusionLidarCam


@MODELS.register_module()
class CoopBEVFusionLidarCamDepthSup(CoopBEVFusionLidarCam):
    """CoopBEVFusionLidarCam that adds the depth loss of `DepthSupLSSTransform` to its losses as `loss_depth`.

    In training the view transform leaves its depth loss (cross-entropy against projected LiDAR depth) in
    `last_depth_loss` after each camera pass. A step can have two passes (partner cameras, then ego cameras);
    the loss is read after each one and the passes are averaged, weighted by their number of images.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._depth_terms = []  # (depth loss, number of images) per camera pass of this step

    def extract_img_feat(self, x, points, lidar2image, camera_intrinsics,
                         camera2lidar, img_aug_matrix, lidar_aug_matrix,
                         img_metas) -> Tensor:
        """Run the parent's camera branch on x, (B, V, C, h, w) images of V cameras, and collect its depth loss."""
        n_img = int(x.shape[0] * x.shape[1])
        out = super().extract_img_feat(
            x, points, lidar2image, camera_intrinsics, camera2lidar,
            img_aug_matrix, lidar_aug_matrix, img_metas)
        # Read the loss now: the next camera pass overwrites it.
        term = getattr(self.view_transform, 'last_depth_loss', None)
        if term is not None:
            self._depth_terms.append((term, n_img))
            self.view_transform.last_depth_loss = None
        return out

    def loss(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """Losses of the parent plus `loss_depth`, the mean of this step's depth losses weighted by image count."""
        self._depth_terms = []
        losses = super().loss(batch_inputs_dict, batch_data_samples, **kwargs)
        if self._depth_terms:
            total = float(sum(n for _, n in self._depth_terms))
            losses['loss_depth'] = sum(
                t * (n / total) for t, n in self._depth_terms)
        self._depth_terms = []
        return losses

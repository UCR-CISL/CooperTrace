# Copyright (c) OpenMMLab. All rights reserved.
"""Single-vehicle detection dataset for OPV2V.

Every entry of the info file (one vehicle at one frame) is an independent sample with 3D boxes in that
vehicle's LiDAR frame. `OPV2VDataset` is the base class of the cooperative and motion datasets.
"""

from typing import Callable, List, Optional, Union

import numpy as np

from mmdet3d.registry import DATASETS
from mmdet3d.structures import LiDARInstance3DBoxes
from .det3d_dataset import Det3DDataset


@DATASETS.register_module()
class OPV2VDataset(Det3DDataset):
    """OPV2V samples of a single vehicle, with one class (`vehicle`).

    `with_velocity` appends the velocity (vx, vy) to every ground-truth box. Boxes whose center lies outside
    `pcd_limit_range` = [x_min, y_min, z_min, x_max, y_max, z_max] (meters, LiDAR frame) are dropped.
    The remaining arguments are those of `Det3DDataset`.
    """

    METAINFO = {
        'classes': ('vehicle',),
        'palette': [(255, 158, 0)],  # Orange for vehicles
    }

    def __init__(self,
                 data_root: str,
                 ann_file: str,
                 pipeline: List[Union[dict, Callable]] = [],
                 box_type_3d: str = 'LiDAR',
                 modality: dict = dict(use_camera=False, use_lidar=True),
                 filter_empty_gt: bool = True,
                 test_mode: bool = False,
                 with_velocity: bool = False,
                 pcd_limit_range: List[float] = [-100, -100, -5, 100, 100, 3],
                 **kwargs) -> None:

        self.with_velocity = with_velocity
        self.pcd_limit_range = pcd_limit_range

        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
            **kwargs)

    def parse_ann_info(self, info: dict) -> Optional[dict]:
        """Build `ann_info`, keeping only the boxes whose center is inside `pcd_limit_range`.
        The info file stores (N, 7) boxes [x, y, z, dx, dy, dz, yaw] in the LiDAR frame, (x, y, z) being the
        geometric center; they are returned as `LiDARInstance3DBoxes`, with (vx, vy) appended if requested."""
        ann_info = super().parse_ann_info(info)

        if ann_info is not None:
            gt_bboxes_3d = ann_info['gt_bboxes_3d']
            gt_labels_3d = ann_info['gt_labels_3d']

            if len(gt_bboxes_3d) > 0:
                # Keep the boxes whose center is inside the range (bounds included).
                pcd_range = np.array(self.pcd_limit_range)
                mask = (
                    (gt_bboxes_3d[:, 0] >= pcd_range[0]) &
                    (gt_bboxes_3d[:, 0] <= pcd_range[3]) &
                    (gt_bboxes_3d[:, 1] >= pcd_range[1]) &
                    (gt_bboxes_3d[:, 1] <= pcd_range[4]) &
                    (gt_bboxes_3d[:, 2] >= pcd_range[2]) &
                    (gt_bboxes_3d[:, 2] <= pcd_range[5])
                )
                gt_bboxes_3d = gt_bboxes_3d[mask]
                gt_labels_3d = gt_labels_3d[mask]

            # Append (vx, vy) to the boxes; NaN velocities become zero.
            if self.with_velocity and 'velocities' in ann_info:
                gt_velocities = ann_info['velocities']
                if len(gt_bboxes_3d) > 0 and len(gt_velocities) > 0:
                    gt_velocities = gt_velocities[mask]
                    nan_mask = np.isnan(gt_velocities[:, 0])
                    gt_velocities[nan_mask] = [0.0, 0.0]
                    gt_bboxes_3d = np.concatenate(
                        [gt_bboxes_3d, gt_velocities], axis=-1)

            # origin=(0.5, 0.5, 0.5): z in the info file is the box center, not the bottom face.
            box_dim = 9 if self.with_velocity else 7
            if len(gt_bboxes_3d) > 0:
                gt_bboxes_3d = LiDARInstance3DBoxes(
                    gt_bboxes_3d,
                    box_dim=gt_bboxes_3d.shape[-1],
                    origin=(0.5, 0.5, 0.5)
                ).convert_to(self.box_mode_3d)
            else:
                gt_bboxes_3d = LiDARInstance3DBoxes(
                    np.zeros((0, box_dim), dtype=np.float32),
                    box_dim=box_dim,
                    origin=(0.5, 0.5, 0.5)
                )

            ann_info['gt_bboxes_3d'] = gt_bboxes_3d
            ann_info['gt_labels_3d'] = gt_labels_3d.astype(np.int64)

        else:
            # No instance in this frame.
            ann_info = dict()
            box_dim = 9 if self.with_velocity else 7
            ann_info['gt_bboxes_3d'] = LiDARInstance3DBoxes(
                np.zeros((0, box_dim), dtype=np.float32),
                box_dim=box_dim,
                origin=(0.5, 0.5, 0.5)
            )
            ann_info['gt_labels_3d'] = np.zeros(0, dtype=np.int64)

        return ann_info

    def parse_data_info(self, info: dict) -> dict:
        """Parse one entry of the info file (absolute paths, `ann_info`) and tag it for the image loader."""
        data_info = super().parse_data_info(info)

        # Dataset tag read by BEVLoadMultiViewImageFromFiles when it builds the camera matrices.
        data_info['dataset'] = 'OPV2V'

        # Sample identifiers; `ego_pose` is the pose of this vehicle's LiDAR in the world frame.
        if 'scenario' in info:
            data_info['scenario'] = info['scenario']
        if 'agent_id' in info:
            data_info['agent_id'] = info['agent_id']
        if 'ego_pose' in info:
            data_info['ego_pose'] = info['ego_pose']

        return data_info

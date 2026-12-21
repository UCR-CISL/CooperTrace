"""Cooperative detection dataset for CooperScene.

Same sample layout as `OPV2VCoopDataset` (the ego plus the partners in range, with partner-to-ego
transforms), for info files that store every pose as a 4x4 LiDAR-to-world matrix. It does not simulate
communication delay, loss or pose noise.
"""

import os.path as osp
from typing import Callable, List, Optional, Union

import numpy as np

from mmdet3d.registry import DATASETS
from .cooperscene_dataset import CooperSceneDataset


def pose_to_matrix(pose):
    """4x4 LiDAR-to-world pose stored as nested lists -> (4, 4) float64 array."""
    return np.array(pose, dtype=np.float64)


def pose_to_position(pose):
    """Translation [x, y, z] (world frame, meters) of a 4x4 LiDAR-to-world pose."""
    T = np.array(pose, dtype=np.float64)
    return T[:3, 3]


@DATASETS.register_module()
class CooperSceneCoopDataset(CooperSceneDataset):
    """Cooperative CooperScene samples: the ego vehicle and up to `max_cav - 1` partners.

    Partners farther than `com_range` meters from the ego (xy distance of the LiDAR poses) are skipped and
    the others are sorted nearest first. Slot 0 of the per-sample arrays is the ego.
    """

    def __init__(self,
                 max_cav: int = 5,
                 com_range: float = 70.0,
                 **kwargs) -> None:
        self.max_cav = max_cav
        self.com_range = com_range
        super().__init__(**kwargs)

    def parse_data_info(self, info: dict) -> dict:
        """Add the partner block: `cooperators` (sensor paths of the used partners), `transformation_matrix`
        (max_cav, 4, 4) from each partner's LiDAR frame to the ego LiDAR frame, and `coop_mask` (max_cav,).
        Slot 0 is the ego, with the identity matrix."""
        data_info = super().parse_data_info(info)

        ego_pose = info.get('ego_pose', None)
        cooperators = info.get('cooperators', [])

        valid_coops = []
        if ego_pose is not None:
            ego_pos = pose_to_position(ego_pose)
            T_ego = pose_to_matrix(ego_pose)  # ego LiDAR -> world
            T_ego_inv = np.linalg.inv(T_ego)  # world -> ego LiDAR

            for coop in cooperators:
                coop_pose = coop['ego_pose']
                coop_pos = pose_to_position(coop_pose)

                # Communication range on the xy distance.
                dist = np.linalg.norm(ego_pos[:2] - coop_pos[:2])
                if dist > self.com_range:
                    continue

                # Partner LiDAR -> world -> ego LiDAR.
                T_cav = pose_to_matrix(coop_pose)
                T_cav_to_ego = T_ego_inv @ T_cav

                # Absolute path, built like the ego path in Det3DDataset.parse_data_info.
                coop_lidar_path = osp.join(
                    self.data_prefix.get('pts', ''),
                    coop['lidar_points']['lidar_path'])

                coop_entry = {
                    'agent_id': coop.get('agent_id', ''),
                    'lidar_path': coop_lidar_path,
                    'num_pts_feats': coop['lidar_points'].get(
                        'num_pts_feats', 4),
                    'transformation_matrix': T_cav_to_ego.astype(
                        np.float32),
                    'dist': float(dist),
                }

                # Partner camera images; their paths get the same prefix as the LiDAR files.
                if 'images' in coop and coop['images']:
                    coop_images = {}
                    for cam_name, cam_info in coop['images'].items():
                        abs_cam_info = dict(cam_info)
                        abs_cam_info['img_path'] = osp.join(
                            self.data_prefix.get('pts', ''),
                            cam_info['img_path'])
                        coop_images[cam_name] = abs_cam_info
                    coop_entry['images'] = coop_images

                valid_coops.append(coop_entry)

            # Nearest partners first: they fill the slots in this order.
            valid_coops.sort(key=lambda x: x['dist'])

        # (max_cav, 4, 4), slot 0 = ego. Unused slots keep the identity so every matrix is invertible.
        t_matrix = np.tile(
            np.eye(4, dtype=np.float32), (self.max_cav, 1, 1))

        coop_mask = np.zeros(self.max_cav, dtype=bool)
        coop_mask[0] = True  # ego is always valid

        coop_infos = []
        for i, coop in enumerate(valid_coops[:self.max_cav - 1]):
            idx = i + 1
            t_matrix[idx] = coop['transformation_matrix']
            coop_mask[idx] = True
            coop_entry = {
                'lidar_path': coop['lidar_path'],
                'num_pts_feats': coop['num_pts_feats'],
            }
            if 'images' in coop and coop['images']:
                coop_entry['images'] = coop['images']
            coop_infos.append(coop_entry)

        data_info['cooperators'] = coop_infos
        data_info['transformation_matrix'] = t_matrix
        data_info['coop_mask'] = coop_mask

        return data_info

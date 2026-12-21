"""Motion dataset for CooperScene.

`CooperSceneMotionDataset` takes object ids, trajectories and clips from `OPV2VMotionDataset` and rebuilds
the partner block with CooperScene rules: a selectable convention for 6-element poses, the roadside unit
excluded by default, and partners ordered by agent id instead of distance.
"""

import os.path as osp

import numpy as np

from mmdet3d.registry import DATASETS
from .opv2v_motion_dataset import OPV2VMotionDataset


def cs_pose_to_matrix(pose):
    """Pose [x, y, z, roll, yaw, pitch] (meters and degrees), or a 4x4 matrix -> 4x4 LiDAR-to-world matrix.
    Rotation of OpenCOOD's `x_to_world` (CARLA, left-handed), equal to Rz(yaw) @ Ry(-pitch) @ Rx(-roll): roll
    and pitch have the opposite sign of `opv2v_coop_dataset.pose_to_matrix`."""
    pose_arr = np.asarray(pose, dtype=np.float64)
    if pose_arr.ndim == 2 and pose_arr.shape == (4, 4):
        return pose_arr

    x, y, z = pose_arr[0], pose_arr[1], pose_arr[2]
    roll = np.radians(pose_arr[3])
    yaw = np.radians(pose_arr[4])
    pitch = np.radians(pose_arr[5])
    c_y, s_y = np.cos(yaw), np.sin(yaw)
    c_r, s_r = np.cos(roll), np.sin(roll)
    c_p, s_p = np.cos(pitch), np.sin(pitch)

    R = np.array([
        [c_p * c_y, c_y * s_p * s_r - s_y * c_r, -c_y * s_p * c_r - s_y * s_r],
        [s_y * c_p, s_y * s_p * s_r + c_y * c_r, -s_y * s_p * c_r + c_y * s_r],
        [s_p, -c_p * s_r, c_p * c_r],
    ])

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


@DATASETS.register_module()
class CooperSceneMotionDataset(OPV2VMotionDataset):
    """CooperScene samples with the ground truth for tracking and motion forecasting.

    `include_infra` keeps the roadside unit (agent id '0') among the partner candidates.
    `coop_pose_convention` selects how 6-element poses become matrices for the partner block:
    'x_to_world' (`cs_pose_to_matrix`) or 'naive' (`opv2v_coop_dataset.pose_to_matrix`).
    """

    def __init__(self,
                 max_cav: int = 3,
                 com_range: float = 70.0,
                 include_infra: bool = False,
                 coop_pose_convention: str = 'x_to_world',
                 **kwargs) -> None:
        assert coop_pose_convention in ('x_to_world', 'naive')
        # The conventions differ in the sign of roll and pitch; use the one the info file was written for.
        self.coop_pose_convention = coop_pose_convention
        self.include_infra = include_infra
        super().__init__(max_cav=max_cav, com_range=com_range, **kwargs)

    def parse_data_info(self, info: dict) -> dict:
        """Run the parent chain, then rebuild `cooperators`, `transformation_matrix` (max_cav, 4, 4) from each
        partner's LiDAR frame to the ego LiDAR frame, and `coop_mask` (max_cav,). Slot 0 is the ego."""
        # The parents edit `info` in place and replace info['cooperators']; keep the raw partner records.
        ego_pose = info.get('ego_pose', None)
        cooperators = list(info.get('cooperators', []))

        # The parent writes a partner block with the OPV2V rules; it is replaced below.
        data_info = super().parse_data_info(info)

        valid_coops = []
        if ego_pose is not None:
            # 'naive': right-handed Rz @ Ry @ Rx. Otherwise the module-level x_to_world version.
            if self.coop_pose_convention == 'naive':
                from .opv2v_coop_dataset import pose_to_matrix as cs_pose_to_matrix  # noqa: F811
            else:
                cs_pose_to_matrix = globals()['cs_pose_to_matrix']
            T_ego = cs_pose_to_matrix(ego_pose)  # ego LiDAR -> world
            ego_pos = T_ego[:3, 3]
            T_ego_inv = np.linalg.inv(T_ego)  # world -> ego LiDAR

            for coop in cooperators:
                aid = str(coop.get('agent_id', ''))
                if aid == '0' and not self.include_infra:
                    continue  # roadside unit
                if aid in getattr(self, 'exclude_agent_ids', set()):
                    continue
                T_cav = cs_pose_to_matrix(coop['ego_pose'])
                dist = float(np.linalg.norm(ego_pos[:2] - T_cav[:2, 3]))
                if dist > self.com_range:
                    continue
                # Simulated message loss, delay and pose noise; the range check above uses the true pose.
                keep, c_pose, c_lidar_rel, c_images = \
                    self._emulate_v2x(info, coop)
                if not keep:
                    continue
                if c_pose is not coop['ego_pose']:
                    T_cav = cs_pose_to_matrix(c_pose)  # delayed or noisy pose
                entry = {
                    'agent_id': aid,
                    'lidar_path': osp.join(
                        self.data_prefix.get('pts', ''), c_lidar_rel),
                    'num_pts_feats': coop['lidar_points'].get(
                        'num_pts_feats', 4),
                    'transformation_matrix':  # partner LiDAR -> world -> ego LiDAR
                        (T_ego_inv @ T_cav).astype(np.float32),
                }
                if c_images:
                    imgs = {}
                    for cam_name, cam_info in c_images.items():
                        abs_cam = dict(cam_info)
                        abs_cam['img_path'] = osp.join(
                            self.data_prefix.get('pts', ''),
                            cam_info['img_path'])
                        imgs[cam_name] = abs_cam
                    entry['images'] = imgs
                valid_coops.append(entry)

            # Slot order: vehicles by ascending agent id (ids must be integers), roadside unit last.
            valid_coops.sort(
                key=lambda c: (1 if c['agent_id'] == '0' else 0,
                               int(c['agent_id'])))

        # Optional cap on the number of partners; the number of slots stays max_cav.
        if getattr(self, 'n_coop_limit', None) is not None:
            valid_coops = valid_coops[:self.n_coop_limit]

        # (max_cav, 4, 4), slot 0 = ego. Unused slots keep the identity so every matrix is invertible.
        t_matrix = np.tile(np.eye(4, dtype=np.float32), (self.max_cav, 1, 1))
        coop_mask = np.zeros(self.max_cav, dtype=bool)
        coop_mask[0] = True  # ego
        coop_infos = []
        for i, coop in enumerate(valid_coops[:self.max_cav - 1]):
            t_matrix[i + 1] = coop['transformation_matrix']
            coop_mask[i + 1] = True
            entry = {'lidar_path': coop['lidar_path'],
                     'num_pts_feats': coop['num_pts_feats']}
            if 'images' in coop:
                entry['images'] = coop['images']
            coop_infos.append(entry)

        data_info['cooperators'] = coop_infos
        data_info['transformation_matrix'] = t_matrix
        data_info['coop_mask'] = coop_mask
        return data_info

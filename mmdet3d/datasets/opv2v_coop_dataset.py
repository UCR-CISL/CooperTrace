"""Cooperative detection dataset for OPV2V.

A sample is the ego vehicle plus the partner vehicles within communication range, each with its sensor
paths and the transform from its LiDAR frame to the ego LiDAR frame. The dataset can also simulate
communication delay, dropped partners and partner pose noise for robustness experiments.
"""

import os.path as osp
from typing import Callable, List, Optional, Union

import re
import zlib

import numpy as np
from mmengine.fileio import load

from mmdet3d.registry import DATASETS
from .opv2v_dataset import OPV2VDataset


def pose_to_matrix(pose):
    """Pose [x, y, z, roll, yaw, pitch] (meters and degrees, yaw before pitch) -> 4x4 LiDAR-to-world matrix.
    The rotation is the right-handed product R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    x, y, z = pose[0], pose[1], pose[2]
    roll, yaw, pitch = np.radians(pose[3]), np.radians(pose[4]), \
        np.radians(pose[5])

    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


@DATASETS.register_module()
class OPV2VCoopDataset(OPV2VDataset):
    """Cooperative OPV2V samples: the ego vehicle and up to `max_cav - 1` partners.

    Partners farther than `com_range` meters from the ego (xy distance of the LiDAR poses) are skipped and
    the others are sorted nearest first. Slot 0 of the per-sample arrays is the ego. The `coop_*` options
    simulate imperfect communication; each one is described in `__init__`.
    """

    def __init__(self,
                 max_cav: int = 5,
                 com_range: float = 70.0,
                 exclude_agent_ids=(),
                 n_coop_limit: Optional[int] = None,
                 coop_delay_frames: int = 0,
                 coop_drop_prob: float = 0.0,
                 coop_pose_noise_xy: float = 0.0,
                 coop_pose_noise_yaw: float = 0.0,
                 coop_seed: int = 0,
                 coop_ts_step: int = 2,
                 coop_delay_random: bool = False,
                 coop_delay_async: bool = False,
                 **kwargs) -> None:
        self.max_cav = max_cav  # agent slots per sample, ego included
        self.com_range = com_range  # communication range in meters
        # Agent ids that are never used as partners.
        self.exclude_agent_ids = {str(a) for a in exclude_agent_ids}
        # If set, keep at most this many (nearest) partners; array shapes still follow max_cav.
        self.n_coop_limit = n_coop_limit
        # Delay: each partner's data and pose are taken from this many frames earlier.
        self.coop_delay_frames = int(coop_delay_frames)
        # Draw the delay of a sample uniformly from {0, ..., coop_delay_frames} instead of fixing it.
        self.coop_delay_random = bool(coop_delay_random)
        # With coop_delay_random, draw a separate delay for every partner of a sample.
        self.coop_delay_async = bool(coop_delay_async)
        # Probability that a partner's message is dropped.
        self.coop_drop_prob = float(coop_drop_prob)
        # Std of the Gaussian noise added to the partner pose: x and y in meters, yaw in degrees.
        self.coop_pose_noise_xy = float(coop_pose_noise_xy)
        self.coop_pose_noise_yaw = float(coop_pose_noise_yaw)
        # Seed of the random draws above, combined with the sample identity (see _sample_rng).
        self.coop_seed = int(coop_seed)
        # Timestamp units between consecutive frames (2 for OPV2V, which is recorded at 10 Hz).
        self.coop_ts_step = int(coop_ts_step)
        self._pose_index = None  # (scenario, agent id, timestamp) -> pose, built when delay is enabled
        self._ts_sorted = {}  # (scenario, agent id) -> sorted timestamps
        # Counters of the simulated conditions, accumulated while the info file is parsed.
        self.cond_stats = dict(partners=0, dropped=0, delayed=0,
                               delay_unavailable=0, pose_noised=0)
        super().__init__(**kwargs)

    def load_data_list(self):
        """Load the info file. With delay enabled, first index all poses by (scenario, agent id, timestamp)."""
        if self.coop_delay_frames > 0:
            ann = load(self.ann_file)
            dl = ann['data_list'] if isinstance(ann, dict) else ann
            idx = {}
            for e in dl:
                ts = int(float(e.get('timestamp', -1)))
                sc = str(e.get('scenario'))
                if e.get('ego_pose') is not None:
                    idx[(sc, str(e.get('agent_id')), ts)] = e['ego_pose']
                # Agents that never appear as the ego are indexed from the partner records.
                for c in e.get('cooperators', []) or []:
                    if c.get('ego_pose') is not None:
                        idx.setdefault((sc, str(c.get('agent_id')), ts),
                                       c['ego_pose'])
            self._pose_index = idx
            ts_by_agent = {}
            for (sc, ag, ts) in idx:
                ts_by_agent.setdefault((sc, ag), []).append(ts)
            self._ts_sorted = {k: sorted(v) for k, v in ts_by_agent.items()}
        return super().load_data_list()

    @staticmethod
    def _retime_path(path, ts_new):
        """Replace the leading frame number of the file name by `ts_new`, keeping its zero-padded width,
        e.g. '.../000068_camera0.png' -> '.../000066_camera0.png'."""
        d, b = osp.split(path)
        stem, ext = osp.splitext(b)
        m = re.match(r'^(\d+)', stem)          # leading frame number, any width
        if m:
            stem = f'{int(ts_new):0{len(m.group(1))}d}' + stem[m.end():]
        return osp.join(d, stem + ext)

    def _sample_rng(self, info):
        """Random generator seeded by the ego sample (scenario, agent id, timestamp) and `coop_seed`."""
        key = f"{info.get('scenario')}|{info.get('agent_id')}|" \
              f"{info.get('timestamp')}|{self.coop_seed}"
        return np.random.default_rng(zlib.crc32(key.encode()))

    # Position of yaw in the 6-element pose [x, y, z, roll, yaw, pitch].
    pose_yaw_index = 4

    def _emulate_v2x(self, info, coop):
        """Apply the simulated message loss, delay and pose noise to one in-range partner.
        Returns (keep, pose, lidar_rel_path, images): keep is False when the message is lost; pose (world
        frame) and paths belong to the delayed frame, and pose includes the noise. Updates `cond_stats`."""
        coop_pose = coop['ego_pose']
        self.cond_stats['partners'] += 1
        self._last_delay = 0  # frames this partner's message is behind, read by parse_data_info
        rng = None
        if (self.coop_drop_prob > 0 or self.coop_pose_noise_xy > 0
                or self.coop_pose_noise_yaw > 0):
            # Seeded by the ego sample only, so every partner of a sample gets the same draws.
            rng = self._sample_rng(info)
        if self.coop_drop_prob > 0 and rng.random() < self.coop_drop_prob:
            self.cond_stats['dropped'] += 1
            return False, None, None, None
        coop_lidar_rel = coop['lidar_points']['lidar_path']
        coop_images_src = coop.get('images') or {}
        k_delay = self.coop_delay_frames
        # Random delay in {0, ..., coop_delay_frames}: seeded per partner if async, else per sample.
        if k_delay > 0 and self.coop_delay_random:
            if self.coop_delay_async:
                key = f"{info.get('scenario')}|{info.get('agent_id')}|{info.get('timestamp')}|" \
                      f"{coop.get('agent_id', '')}|{self.coop_seed}"
                k_delay = int(np.random.default_rng(zlib.crc32(key.encode())).integers(0, self.coop_delay_frames + 1))
            else:
                rng = rng or self._sample_rng(info)
                k_delay = int(rng.integers(0, self.coop_delay_frames + 1))
        if k_delay > 0:
            sc = str(info.get('scenario'))
            ag = str(coop.get('agent_id', ''))
            ts_now = int(float(info.get('timestamp', 0)))
            ts_d = ts_now - k_delay * self.coop_ts_step
            pose_d = (self._pose_index or {}).get((sc, ag, ts_d))
            # No frame at ts_d: fall back to the last earlier frame (else the first), if before the current one.
            if pose_d is None and self._ts_sorted:
                tl = self._ts_sorted.get((sc, ag))
                if tl:
                    import bisect
                    pos = bisect.bisect_right(tl, ts_d) - 1
                    ts_c = tl[max(0, pos)]
                    if ts_c < ts_now:
                        ts_d = ts_c
                        pose_d = self._pose_index.get((sc, ag, ts_d))
                        self.cond_stats['delay_clamped'] = \
                            self.cond_stats.get('delay_clamped', 0) + 1
            if pose_d is not None:
                # Use the pose and the sensor files of the delayed frame.
                coop_pose = pose_d
                coop_lidar_rel = self._retime_path(coop_lidar_rel, ts_d)
                coop_images_src = {
                    k: dict(v, img_path=self._retime_path(v['img_path'], ts_d))
                    for k, v in coop_images_src.items()}
                self.cond_stats['delayed'] += 1
                self._last_delay = int(round((ts_now - ts_d) / max(self.coop_ts_step, 1)))
            else:
                self.cond_stats['delay_unavailable'] += 1  # the current frame is used instead
        # Noise on x, y (meters) and yaw (degrees) of the 6-element world pose.
        if self.coop_pose_noise_xy > 0 or self.coop_pose_noise_yaw > 0:
            coop_pose = list(coop_pose)
            coop_pose[0] += rng.normal(0, self.coop_pose_noise_xy)
            coop_pose[1] += rng.normal(0, self.coop_pose_noise_xy)
            coop_pose[self.pose_yaw_index] += rng.normal(0, self.coop_pose_noise_yaw)
            self.cond_stats['pose_noised'] += 1
        return True, coop_pose, coop_lidar_rel, coop_images_src

    def parse_data_info(self, info: dict) -> dict:
        """Add the partner block: `cooperators` (sensor paths of the used partners), `transformation_matrix`
        (max_cav, 4, 4) from each partner's LiDAR frame to the ego LiDAR frame, `coop_mask` (max_cav,) and
        `coop_delay` (max_cav,) in frames. Slot 0 is the ego, with the identity matrix."""
        data_info = super().parse_data_info(info)

        ego_pose = info.get('ego_pose', None)
        cooperators = info.get('cooperators', [])

        valid_coops = []
        if ego_pose is not None:
            ego_pos = np.array(ego_pose[:3])
            T_ego = pose_to_matrix(ego_pose)  # ego LiDAR -> world
            T_ego_inv = np.linalg.inv(T_ego)  # world -> ego LiDAR

            for coop in cooperators:
                if str(coop.get('agent_id', '')) in self.exclude_agent_ids:
                    continue
                coop_pose = coop['ego_pose']
                coop_pos = np.array(coop_pose[:3])

                # Communication range on the xy distance, using the true current pose of the partner.
                dist = np.linalg.norm(ego_pos[:2] - coop_pos[:2])
                if dist > self.com_range:
                    continue

                # Simulated message loss, delay and pose noise.
                keep, coop_pose, coop_lidar_rel, coop_images_src = \
                    self._emulate_v2x(info, coop)
                if not keep:
                    continue

                # Partner LiDAR (at its possibly delayed frame) -> world -> ego LiDAR (current frame).
                T_cav = pose_to_matrix(coop_pose)
                T_cav_to_ego = T_ego_inv @ T_cav

                # Absolute path, built like the ego path in Det3DDataset.parse_data_info.
                coop_lidar_path = osp.join(
                    self.data_prefix.get('pts', ''), coop_lidar_rel)

                coop_entry = {
                    'delay': int(getattr(self, '_last_delay', 0)),
                    'agent_id': coop.get('agent_id', ''),
                    'lidar_path': coop_lidar_path,
                    'num_pts_feats': coop['lidar_points'].get(
                        'num_pts_feats', 4),
                    'transformation_matrix': T_cav_to_ego.astype(
                        np.float32),
                    'dist': float(dist),
                }

                # Partner camera images; their paths get the same prefix as the LiDAR files.
                if coop_images_src:
                    coop_images = {}
                    for cam_name, cam_info in coop_images_src.items():
                        abs_cam_info = dict(cam_info)
                        abs_cam_info['img_path'] = osp.join(
                            self.data_prefix.get('pts', ''),
                            cam_info['img_path'])
                        coop_images[cam_name] = abs_cam_info
                    coop_entry['images'] = coop_images

                valid_coops.append(coop_entry)

            # Nearest partners first: they fill the slots in this order.
            valid_coops.sort(key=lambda x: x['dist'])

        # Optional cap on the number of partners; the number of slots stays max_cav.
        if self.n_coop_limit is not None:
            valid_coops = valid_coops[:self.n_coop_limit]

        # (max_cav, 4, 4), slot 0 = ego. Unused slots keep the identity so every matrix is invertible.
        t_matrix = np.tile(
            np.eye(4, dtype=np.float32), (self.max_cav, 1, 1))

        coop_mask = np.zeros(self.max_cav, dtype=bool)
        coop_mask[0] = True  # ego is always valid
        coop_delay = np.zeros(self.max_cav, dtype=np.int64)   # per slot, frames behind (ego = 0)

        coop_infos = []
        for i, coop in enumerate(valid_coops[:self.max_cav - 1]):
            idx = i + 1  # 0 is ego
            t_matrix[idx] = coop['transformation_matrix']
            coop_mask[idx] = True
            coop_delay[idx] = coop.get('delay', 0)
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
        data_info['coop_delay'] = coop_delay

        return data_info

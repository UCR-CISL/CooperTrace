"""Motion dataset for data in the OPV2V format (OPV2V itself, and V2X-Seq after conversion).

Adds to the cooperative samples what tracking and motion forecasting need: object ids, past and future
trajectories, optional map labels, and clips of consecutive frames for training. The info file must
already contain the trajectory fields.
"""

import os.path as osp
import pickle
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from mmdet3d.registry import DATASETS
from .opv2v_coop_dataset import OPV2VCoopDataset


@DATASETS.register_module()
class OPV2VMotionDataset(OPV2VCoopDataset):
    """Cooperative samples with the ground truth for tracking and motion forecasting.

    With `queue_length` > 1 a training item is a clip of that many consecutive frames of one vehicle; in
    test mode every item is a single frame. Object ids and trajectories come from the info file, map
    labels from the pickle at `map_labels_path`.
    """

    def __init__(self,
                 future_steps: int = 12,
                 past_steps: int = 4,
                 map_labels_path: Optional[str] = None,
                 max_agents: int = 50,
                 queue_length: int = 1,
                 **kwargs) -> None:
        # T and Tp: they only size the empty arrays of frames whose info entry has no trajectories.
        self.future_steps = future_steps
        self.past_steps = past_steps
        self.max_agents = max_agents  # maximum number of objects per frame
        self.map_labels_path = map_labels_path  # pickle indexed [scenario][agent id][timestamp]
        self.queue_length = queue_length  # frames per training clip, 1 = single frames
        self._map_labels = None  # loaded on first access
        self._prev_idx_map = {}  # index -> index of the previous frame, filled in full_init

        super().__init__(**kwargs)

    def full_init(self):
        """Same steps as `BaseDataset.full_init`, plus the previous-frame index, which must be built while
        `data_list` is still a list of dicts (serialization empties it)."""
        if self._fully_initialized:
            return

        self.data_list = self.load_data_list()
        self.data_list = self.filter_data()
        if self._indices is not None:
            self.data_list = self._get_unserialized_subset(self._indices)

        if self.queue_length > 1:
            self._build_temporal_index()

        if self.serialize_data:
            self.data_bytes, self.data_address = self._serialize_data()

        self._fully_initialized = True

    @property
    def map_labels(self):
        """Map labels, loaded from `map_labels_path` on first access (None when no path is given)."""
        if self._map_labels is None and self.map_labels_path is not None:
            print(f'Loading map labels from {self.map_labels_path}...')
            import sys
            # The pickle may hold LiDARInstanceLines objects; without the class a stand-in is used.
            try:
                from projects.GenAD.genad.map_utils import LiDARInstanceLines
            except ImportError:
                class LiDARInstanceLines:
                    def __init__(self, *args, **kwargs):
                        pass
                # Make the stand-in importable as mmdet3d.datasets.map_utils.LiDARInstanceLines.
                import types
                mock_module = types.ModuleType('mmdet3d.datasets.map_utils')
                mock_module.LiDARInstanceLines = LiDARInstanceLines
                sys.modules['mmdet3d.datasets.map_utils'] = mock_module

            with open(self.map_labels_path, 'rb') as f:
                self._map_labels = pickle.load(f)
            print(f'Loaded map labels: {len(self._map_labels)} scenarios')
        return self._map_labels

    def parse_data_info(self, info: dict) -> dict:
        """Add the ground truth for tracking and motion, index-aligned with the range-filtered boxes: current
        boxes, object ids, future and past trajectories with masks, plus map labels and BEV map paths.
        Boxes and trajectories are expressed in the ego LiDAR frame of the current frame."""
        # Same center-in-range mask as parse_ann_info, recomputed to filter the per-object arrays below.
        instances = info.get('instances', [])
        if len(instances) > 0:
            bboxes_raw = np.array([inst['bbox_3d'] for inst in instances])
            pcd_range = np.array(self.pcd_limit_range)
            range_mask = (
                (bboxes_raw[:, 0] >= pcd_range[0]) &
                (bboxes_raw[:, 0] <= pcd_range[3]) &
                (bboxes_raw[:, 1] >= pcd_range[1]) &
                (bboxes_raw[:, 1] <= pcd_range[4]) &
                (bboxes_raw[:, 2] >= pcd_range[2]) &
                (bboxes_raw[:, 2] <= pcd_range[5])
            )
        else:
            range_mask = np.ones(0, dtype=bool)

        data_info = super().parse_data_info(info)

        # Current boxes of the kept objects: (N, 2) xy centers and (N, 7) [x, y, z, dx, dy, dz, yaw].
        if len(instances) > 0:
            data_info['gt_cur_centers'] = bboxes_raw[range_mask][:, :2].astype(
                np.float32)
            data_info['gt_cur_boxes'] = bboxes_raw[range_mask][:, :7].astype(
                np.float32)
        else:
            data_info['gt_cur_centers'] = np.zeros((0, 2), dtype=np.float32)
            data_info['gt_cur_boxes'] = np.zeros((0, 7), dtype=np.float32)

        # (N, T, 2) future xy and (N, T) mask; xy are offsets from the object's current center.
        if 'gt_fut_traj' in info:
            data_info['gt_fut_traj'] = info['gt_fut_traj'][range_mask].astype(
                np.float32)
            data_info['gt_fut_traj_mask'] = info[
                'gt_fut_traj_mask'][range_mask].astype(np.float32)
        else:
            data_info['gt_fut_traj'] = np.zeros(
                (0, self.future_steps, 2), dtype=np.float32)
            data_info['gt_fut_traj_mask'] = np.zeros(
                (0, self.future_steps), dtype=np.float32)

        # (N, Tp, 2) past xy, most recent step first, and (N, Tp) mask; same offsets as the future.
        if 'gt_past_traj' in info:
            data_info['gt_past_traj'] = info[
                'gt_past_traj'][range_mask].astype(np.float32)
            data_info['gt_past_traj_mask'] = info[
                'gt_past_traj_mask'][range_mask].astype(np.float32)
        else:
            data_info['gt_past_traj'] = np.zeros(
                (0, self.past_steps, 2), dtype=np.float32)
            data_info['gt_past_traj_mask'] = np.zeros(
                (0, self.past_steps), dtype=np.float32)

        gt_vids = info.get('gt_vehicle_ids', [])
        if len(gt_vids) > 0:
            data_info['gt_vehicle_ids'] = np.array(
                gt_vids)[range_mask].tolist()
        else:
            data_info['gt_vehicle_ids'] = []

        # Neighbor-frame indices as stored in the info file; clips use _prev_idx_map instead.
        data_info['prev_idx'] = info.get('prev_idx', -1)
        data_info['next_idx'] = info.get('next_idx', -1)

        # Paths of the BEV map images: data_root / first part of lidar_path / scenario / agent id / frame.
        lidar_path = info.get('lidar_points', {}).get('lidar_path', '')
        if lidar_path:
            split = lidar_path.split('/')[0]
            scenario = str(info.get('scenario', ''))
            agent_id = str(info.get('agent_id', ''))
            timestamp = int(info.get('timestamp', 0))
            ts_str = f'{timestamp:06d}'
            base_dir = osp.join(self.data_root, split, scenario, agent_id)
            data_info['bev_map_paths'] = {
                'bev_lane': osp.join(base_dir, f'{ts_str}_bev_lane.png'),
                'bev_static': osp.join(base_dir, f'{ts_str}_bev_static.png'),
                'bev_dynamic': osp.join(base_dir, f'{ts_str}_bev_dynamic.png'),
            }
        else:
            data_info['bev_map_paths'] = {}

        # Map labels of this (scenario, agent id, frame); None when the pickle has no entry for it.
        if self.map_labels is not None:
            scenario = str(info.get('scenario', ''))
            agent_id = str(info.get('agent_id', ''))
            timestamp = str(int(info.get('timestamp', 0)))

            map_data = None
            if scenario in self.map_labels:
                agent_map = self.map_labels[scenario]
                if agent_id in agent_map:
                    ts_map = agent_map[agent_id]
                    if timestamp in ts_map:
                        map_data = ts_map[timestamp]

            if map_data is not None:
                data_info['map_gt'] = map_data
            else:
                data_info['map_gt'] = None

        return data_info

    def _build_temporal_index(self):
        """Fill `_prev_idx_map`: index in the loaded data list (after filtering and subsetting) -> index of the
        previous frame of the same (scenario, agent id), in timestamp order."""
        from collections import defaultdict
        scene_frames = defaultdict(list)
        for filtered_idx, info in enumerate(self.data_list):
            key = (str(info.get('scenario', '')),
                   str(info.get('agent_id', '')))
            ts = int(info.get('timestamp', -1))
            scene_frames[key].append((ts, filtered_idx))

        for key in scene_frames:
            scene_frames[key].sort()

        self._prev_idx_map = {}
        for key, frames in scene_frames.items():
            for i, (ts, fidx) in enumerate(frames):
                if i > 0:
                    self._prev_idx_map[fidx] = frames[i - 1][1]

        print(f'Built temporal index: {len(self._prev_idx_map)} frames '
              f'have previous frames, {len(scene_frames)} sequences')

    def _get_queue_indices(self, idx: int) -> list:
        """Indices of the clip that ends at `idx`, oldest first: [t-(Q-1), ..., t-1, t]. When the sequence
        starts later, the clip is padded by repeating its earliest frame."""
        indices = [idx]
        curr_idx = idx
        for _ in range(self.queue_length - 1):
            prev_idx = self._prev_idx_map.get(curr_idx, None)
            if prev_idx is not None:
                indices.insert(0, prev_idx)
                curr_idx = prev_idx
            else:
                indices.insert(0, indices[0])
        return indices

    def prepare_data(self, idx: int):
        """Return one frame; for `queue_length` > 1 in training, the current frame with the whole clip under
        `temporal_queue`. Every frame of the clip goes through the pipeline on its own, and the result is None
        if one of them is rejected."""
        if self.queue_length <= 1 or self.test_mode:
            return super().prepare_data(idx)

        from projects.CooperTrace.coopertrace.data_preprocessor import TemporalQueue

        indices = self._get_queue_indices(idx)

        queue_data = []
        for fidx in indices:
            data = super().prepare_data(fidx)
            if data is None:
                return None  # trigger retry in __getitem__
            queue_data.append(data)

        # The last frame of the clip is the current one; it carries the clip.
        result = queue_data[-1]
        result['temporal_queue'] = TemporalQueue(queue_data)
        return result

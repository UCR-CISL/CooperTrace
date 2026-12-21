"""Single-vehicle detection dataset for CooperScene (real-world multi-vehicle data).

The detection info files have the OPV2V layout, except that `ego_pose` is a 4x4 LiDAR-to-world matrix instead
of a 6-element list. Single-vehicle samples only pass the pose through, so `OPV2VDataset` is reused unchanged.
"""

from typing import Callable, List, Optional, Union

from mmdet3d.registry import DATASETS
from .opv2v_dataset import OPV2VDataset


@DATASETS.register_module()
class CooperSceneDataset(OPV2VDataset):
    """CooperScene samples of a single vehicle; same behavior as `OPV2VDataset`."""

    METAINFO = {
        'classes': ('vehicle',),
        'palette': [(255, 158, 0)],
    }

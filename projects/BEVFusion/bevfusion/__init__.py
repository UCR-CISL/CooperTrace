from .bevfusion import BEVFusion
from .bevfusion_necks import GeneralizedLSSFPN
from .coop_bevfusion import (CoopBEVFusion, CoopBEVFusionLidarCam,
                             CoopDet3DDataPreprocessor)
from .coop_transforms import (CoopPack3DDetInputs, LoadCoopCameraData,
                              LoadCoopPointsFromFile)
from .depth_lss import DepthLSSTransform, DepthSupLSSTransform, LSSTransform
from .loading import BEVLoadMultiViewImageFromFiles
from .sparse_encoder import BEVFusionSparseEncoder
from .sttf import STTF
from .freeze_hook import FreezeModulesHook
from .swap_fusion import SwapFusionEncoder
from .transformer import TransformerDecoderLayer
from .transforms_3d import (BEVFusionGlobalRotScaleTrans,
                            BEVFusionRandomFlip3D, GridMask, ImageAug3D)
from .transfusion_head import ConvFuser, TransFusionHead, ZeroInitFuser
from .utils import (BBoxBEVL1Cost, HeuristicAssigner3D, HungarianAssigner3D,
                    IoU3DCost, TransFusionBBoxCoder)

# Convolution weights saved by a different spconv version have their dimensions in another order. Permute such a
# tensor while a checkpoint is loaded instead of failing on the shape mismatch.
try:
    import torch
    import torch.nn as nn

    orig_load_from_state_dict = nn.Module._load_from_state_dict

    def patched_module_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for name, param in self._parameters.items():
            if param is None:
                continue
            key = prefix + name
            if key in state_dict:
                val = state_dict[key]
                if hasattr(val, 'shape') and val.shape != param.shape and len(val.shape) >= 3:
                    if val.shape[0] == param.shape[-1] and val.shape[-1] == param.shape[-2]:
                        dims = list(range(1, len(val.shape))) + [0]
                        state_dict[key] = val.permute(*dims).contiguous()
                    elif val.shape[-1] == param.shape[0] and val.shape[-2] == param.shape[-1]:
                        dims = [len(val.shape) - 1] + list(range(len(val.shape) - 1))
                        state_dict[key] = val.permute(*dims).contiguous()
        return orig_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    nn.Module._load_from_state_dict = patched_module_load_from_state_dict
except Exception:
    pass
except Exception:
    pass

__all__ = [
    'FreezeModulesHook',
    'BEVFusion', 'CoopBEVFusion', 'CoopBEVFusionLidarCam',
    'CoopDet3DDataPreprocessor',
    'TransFusionHead', 'ConvFuser', 'ImageAug3D', 'GridMask',
    'GeneralizedLSSFPN', 'HungarianAssigner3D', 'BBoxBEVL1Cost', 'IoU3DCost',
    'HeuristicAssigner3D', 'DepthLSSTransform', 'LSSTransform',
    'DepthSupLSSTransform',
    'BEVLoadMultiViewImageFromFiles', 'BEVFusionSparseEncoder',
    'TransformerDecoderLayer', 'BEVFusionRandomFlip3D',
    'BEVFusionGlobalRotScaleTrans',
    'STTF', 'SwapFusionEncoder',
    'LoadCoopPointsFromFile', 'LoadCoopCameraData', 'CoopPack3DDetInputs',
    'TransFusionBBoxCoder',
]

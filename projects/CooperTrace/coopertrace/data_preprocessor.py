"""Data preprocessor for training on clips of consecutive frames."""

import torch
from mmdet3d.registry import MODELS
from mmdet3d.models import Det3DDataPreprocessor


class TemporalQueue:
    """Holds the frames of one clip so that the default collate function does not recurse into them.

    Each frame is a dict with the 'inputs' and 'data_samples' produced by the packing transform.
    """

    def __init__(self, frames):
        self.frames = frames  # list of frame dicts, oldest first


@MODELS.register_module()
class QueueDet3DDataPreprocessor(Det3DDataPreprocessor):
    """Det3DDataPreprocessor that also accepts a clip.

    In training, when the batch carries a `temporal_queue`, every frame of the clip is preprocessed on its own and the
    model receives `inputs_queue` / `data_samples_queue`. Otherwise it behaves like Det3DDataPreprocessor.
    """

    def forward(self, data, training=False):
        temporal_queue = None
        if isinstance(data, dict) and 'temporal_queue' in data:
            tq_list = data.pop('temporal_queue')
            if isinstance(tq_list, list):
                temporal_queue = tq_list[0]
            else:
                temporal_queue = tq_list

        if temporal_queue is not None and training:
            return self._process_queue(temporal_queue, training)

        return super().forward(data, training)

    def _process_queue(self, temporal_queue, training):
        """Run the parent preprocessing on every frame of the clip."""
        frames = temporal_queue.frames

        inputs_queue = []
        data_samples_queue = []

        for frame_data in frames:
            # A frame may carry points, images or both; pass on whatever the pipeline packed.
            frame_inputs = {}
            if 'points' in frame_data['inputs']:
                frame_inputs['points'] = [frame_data['inputs']['points']]
            if 'img' in frame_data['inputs']:
                frame_inputs['img'] = [frame_data['inputs']['img']]
            assert frame_inputs, 'queue frame packed neither points nor img'
            single_batch = {
                'inputs': frame_inputs,
                'data_samples': [frame_data['data_samples']],
            }
            processed = super().forward(single_batch, training)
            inputs_queue.append(processed['inputs'])
            data_samples_queue.append(processed['data_samples'][0])

        return {
            'inputs_queue': inputs_queue,
            'data_samples_queue': data_samples_queue,
        }

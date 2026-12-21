# Copyright (c) OpenMMLab. All rights reserved.
"""Detection metrics used by the detector configs of OPV2V, V2X-Seq and CooperScene; single class 'vehicle'.

`OPV2VMetric` reports average precision in BEV and in 3D at several IoU thresholds, following the OpenCOOD
evaluation: greedy matching per frame in score order, detections of all frames ranked by score, area under the
interpolated precision-recall curve. `OPV2VDistBinnedMetric` reports recall per ground-truth distance bin.
Ground truth comes with the data samples; the metrics apply no range or score filter of their own.
"""

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log

from mmdet3d.registry import METRICS
from mmdet3d.structures import LiDARInstance3DBoxes


def compute_bev_iou_cuda(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """Rotated IoU in the ground plane, (N, M), between boxes (N, 7) and (M, 7) [x, y, z, dx, dy, dz, yaw].

    Computed with `mmcv.ops.box_iou_rotated` on the device of the inputs."""
    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return torch.zeros((pred_boxes.shape[0], gt_boxes.shape[0]),
                          device=pred_boxes.device)

    pred_bev = torch.cat([
        pred_boxes[:, 0:2],   # x, y
        pred_boxes[:, 3:5],   # dx, dy
        pred_boxes[:, 6:7],   # yaw
    ], dim=1)  # (N, 5)

    gt_bev = torch.cat([
        gt_boxes[:, 0:2],
        gt_boxes[:, 3:5],
        gt_boxes[:, 6:7],
    ], dim=1)  # (M, 5)

    try:
        from mmcv.ops import box_iou_rotated
        iou_matrix = box_iou_rotated(pred_bev, gt_bev, aligned=False)
    except ImportError:
        # fallback without mmcv.ops; note that `overlaps` returns the 3D IoU of the boxes
        pred_boxes_3d = LiDARInstance3DBoxes(pred_boxes)
        gt_boxes_3d = LiDARInstance3DBoxes(gt_boxes)
        iou_matrix = pred_boxes_3d.overlaps(pred_boxes_3d, gt_boxes_3d, mode='iou')

    return iou_matrix


def compute_3d_iou_cuda(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor,
                        bev_iou_matrix: torch.Tensor) -> torch.Tensor:
    """3D IoU (N, M) of upright boxes, from their BEV IoU matrix (N, M) and their overlap along z.

    Boxes are (N, 7) and (M, 7) [x, y, z, dx, dy, dz, yaw]; z is read as the vertical center of a box."""
    N = pred_boxes.shape[0]
    M = gt_boxes.shape[0]

    if N == 0 or M == 0:
        return torch.zeros((N, M), device=pred_boxes.device)

    pred_areas = pred_boxes[:, 3] * pred_boxes[:, 4]  # (N,)
    gt_areas = gt_boxes[:, 3] * gt_boxes[:, 4]  # (M,)

    # BEV intersection area from the IoU: inter = IoU * (area1 + area2) / (1 + IoU)
    sum_areas = pred_areas[:, None] + gt_areas[None, :]  # (N, M)
    inter_areas = bev_iou_matrix * sum_areas / (1 + bev_iou_matrix + 1e-10)

    # vertical extent of each box, z -/+ dz / 2
    pred_z_min = pred_boxes[:, 2] - pred_boxes[:, 5] / 2  # (N,)
    pred_z_max = pred_boxes[:, 2] + pred_boxes[:, 5] / 2
    gt_z_min = gt_boxes[:, 2] - gt_boxes[:, 5] / 2  # (M,)
    gt_z_max = gt_boxes[:, 2] + gt_boxes[:, 5] / 2

    z_overlap = torch.clamp(
        torch.min(pred_z_max[:, None], gt_z_max[None, :]) -
        torch.max(pred_z_min[:, None], gt_z_min[None, :]),
        min=0)  # (N, M)

    pred_volumes = pred_areas * pred_boxes[:, 5]  # (N,)
    gt_volumes = gt_areas * gt_boxes[:, 5]  # (M,)

    inter_volumes = inter_areas * z_overlap
    union_volumes = pred_volumes[:, None] + gt_volumes[None, :] - inter_volumes

    iou_3d = torch.where(union_volumes > 1e-10,
                         inter_volumes / union_volumes,
                         torch.zeros_like(union_volumes))

    return iou_3d


def voc_ap(rec: List[float], prec: List[float]) -> float:
    """Average precision: area under the precision-recall curve with all-point interpolation (as in VOC 2010).

    rec, prec: recall and precision after each detection, detections sorted by decreasing score."""
    rec = rec.copy()
    prec = prec.copy()
    rec.insert(0, 0.0)
    rec.append(1.0)
    mrec = rec[:]

    prec.insert(0, 0.0)
    prec.append(0.0)
    mpre = prec[:]

    # precision envelope: the best precision reached at this or any higher recall
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    i_list = []
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            i_list.append(i)

    ap = 0.0
    for i in i_list:
        ap += ((mrec[i] - mrec[i - 1]) * mpre[i])

    return ap


def calculate_ap(results: List[dict], iou_thresh: float, use_3d_iou: bool = False,
                 device: str = 'cuda') -> float:
    """Average precision of class 0 over all frames at one IoU threshold (BEV IoU, or 3D IoU if `use_3d_iou`).

    results: one dict per frame with numpy arrays pred_bboxes (N, 7+), pred_scores (N,), pred_labels (N,),
    gt_bboxes (M, 7+) and gt_labels (M,). The IoU runs on `device` (CPU if CUDA is not available)."""
    all_scores = []
    all_tp = []
    all_fp = []
    total_gt = 0

    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    for result in results:
        pred_bboxes = result['pred_bboxes']
        pred_scores = result['pred_scores']
        pred_labels = result['pred_labels']
        gt_bboxes = result['gt_bboxes']
        gt_labels = result['gt_labels']

        # single class: label 0 is 'vehicle'
        pred_mask = pred_labels == 0
        gt_mask = gt_labels == 0

        pred_bboxes_cls = pred_bboxes[pred_mask]
        pred_scores_cls = pred_scores[pred_mask]
        gt_bboxes_cls = gt_bboxes[gt_mask]

        total_gt += len(gt_bboxes_cls)

        if len(pred_bboxes_cls) == 0:
            continue

        if len(gt_bboxes_cls) == 0:
            # no ground truth in this frame: every detection is a false positive
            all_scores.extend(pred_scores_cls.tolist())
            all_fp.extend([1] * len(pred_bboxes_cls))
            all_tp.extend([0] * len(pred_bboxes_cls))
            continue

        pred_tensor = torch.from_numpy(pred_bboxes_cls[:, :7]).float().to(device)
        gt_tensor = torch.from_numpy(gt_bboxes_cls[:, :7]).float().to(device)

        bev_iou_matrix = compute_bev_iou_cuda(pred_tensor, gt_tensor)

        if use_3d_iou:
            iou_matrix = compute_3d_iou_cuda(pred_tensor, gt_tensor, bev_iou_matrix)
        else:
            iou_matrix = bev_iou_matrix

        iou_matrix = iou_matrix.cpu().numpy()

        # greedy matching in score order; each ground-truth box can be matched once
        score_order = np.argsort(-pred_scores_cls)
        gt_matched = np.zeros(len(gt_bboxes_cls), dtype=bool)

        for pred_idx in score_order:
            all_scores.append(pred_scores_cls[pred_idx])

            if gt_matched.all():
                all_fp.append(1)
                all_tp.append(0)
                continue

            # best ground-truth box among those still unmatched
            ious = iou_matrix[pred_idx].copy()
            ious[gt_matched] = -1
            best_gt_idx = np.argmax(ious)
            best_iou = ious[best_gt_idx]

            if best_iou >= iou_thresh:
                all_tp.append(1)
                all_fp.append(0)
                gt_matched[best_gt_idx] = True
            else:
                all_tp.append(0)
                all_fp.append(1)

    if total_gt == 0 or len(all_tp) == 0:
        return 0.0

    # rank the detections of all frames by score, then accumulate precision and recall
    sorted_indices = np.argsort(-np.array(all_scores))
    all_tp = np.array(all_tp)[sorted_indices]
    all_fp = np.array(all_fp)[sorted_indices]

    tp_cumsum = np.cumsum(all_tp)
    fp_cumsum = np.cumsum(all_fp)

    rec = (tp_cumsum / total_gt).tolist()
    prec = (tp_cumsum / (tp_cumsum + fp_cumsum)).tolist()

    return voc_ap(rec, prec)


@METRICS.register_module()
class OPV2VMetric(BaseMetric):
    """AP in BEV and in 3D of the 'vehicle' class (label 0) at each IoU threshold, and the means over the thresholds.

    Predictions and ground truth are read from the data samples (`pred_instances_3d`, `eval_ann_info`).
    Args: iou_thresholds (list[float]): the IoU thresholds. `ann_file`, `metric` and `backend_args` are stored
    and not read by the metric.
    """

    def __init__(self,
                 ann_file: str,
                 metric: Union[str, List[str]] = 'bbox',
                 iou_thresholds: List[float] = [0.3, 0.5, 0.7],
                 prefix: Optional[str] = None,
                 collect_device: str = 'cpu',
                 backend_args: Optional[dict] = None) -> None:
        self.default_prefix = 'OPV2V metric'
        super(OPV2VMetric, self).__init__(
            collect_device=collect_device, prefix=prefix)

        self.ann_file = ann_file
        self.iou_thresholds = iou_thresholds
        self.backend_args = backend_args
        self.metrics = metric if isinstance(metric, list) else [metric]

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Store predictions and ground truth of one batch as numpy arrays, one result dict per sample.

        Boxes are the tensors of the box objects: (N, 7+) [x, y, z, dx, dy, dz, yaw] with z at the box bottom."""
        for data_sample in data_samples:
            result = dict()
            pred_3d = data_sample['pred_instances_3d']

            pred_bboxes = pred_3d['bboxes_3d'].tensor.cpu().numpy()
            pred_scores = pred_3d['scores_3d'].cpu().numpy()
            pred_labels = pred_3d['labels_3d'].cpu().numpy()

            result['pred_bboxes'] = pred_bboxes
            result['pred_scores'] = pred_scores
            result['pred_labels'] = pred_labels
            result['sample_idx'] = data_sample['sample_idx']

            # ground truth: `eval_ann_info` (dataset in test mode), else `gt_instances_3d`
            if 'eval_ann_info' in data_sample:
                gt_bboxes_raw = data_sample['eval_ann_info']['gt_bboxes_3d']
                gt_labels_raw = data_sample['eval_ann_info']['gt_labels_3d']
            elif 'gt_instances_3d' in data_sample:
                gt_bboxes_raw = data_sample['gt_instances_3d']['bboxes_3d']
                gt_labels_raw = data_sample['gt_instances_3d']['labels_3d']
            else:
                gt_bboxes_raw = None
                gt_labels_raw = None

            if gt_bboxes_raw is None:
                gt_bboxes = np.zeros((0, 7))
                gt_labels = np.zeros(0, dtype=np.int64)
            else:
                if hasattr(gt_bboxes_raw, 'tensor'):
                    gt_bboxes = gt_bboxes_raw.tensor.cpu().numpy()
                elif hasattr(gt_bboxes_raw, 'cpu'):
                    gt_bboxes = gt_bboxes_raw.cpu().numpy()
                else:
                    gt_bboxes = np.array(gt_bboxes_raw)

                if hasattr(gt_labels_raw, 'cpu'):
                    gt_labels = gt_labels_raw.cpu().numpy()
                else:
                    gt_labels = np.array(gt_labels_raw)

            result['gt_bboxes'] = gt_bboxes
            result['gt_labels'] = gt_labels

            self.results.append(result)

    def compute_metrics(self, results: List[dict]) -> Dict[str, float]:
        """Return and log 'AP_BEV@t' and 'AP_3D@t' for each IoU threshold t, and their means 'mAP_BEV', 'mAP_3D'."""
        logger: MMLogger = MMLogger.get_current_instance()

        metrics_dict = {}

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print_log('\n' + '='*60, logger=logger)
        print_log(f'OPV2V Evaluation Results (using {device.upper()})', logger=logger)
        print_log('='*60, logger=logger)

        for iou_thresh in self.iou_thresholds:
            ap_bev = calculate_ap(results, iou_thresh, use_3d_iou=False, device=device)
            metrics_dict[f'AP_BEV@{iou_thresh}'] = ap_bev

            ap_3d = calculate_ap(results, iou_thresh, use_3d_iou=True, device=device)
            metrics_dict[f'AP_3D@{iou_thresh}'] = ap_3d

            print_log(f'\n--- IoU Threshold: {iou_thresh} ---', logger=logger)
            print_log(f'  AP_BEV (2D): {ap_bev:.4f}', logger=logger)
            print_log(f'  AP_3D:       {ap_3d:.4f}', logger=logger)

        # means over the IoU thresholds
        mAP_bev = np.mean([metrics_dict[f'AP_BEV@{t}'] for t in self.iou_thresholds])
        mAP_3d = np.mean([metrics_dict[f'AP_3D@{t}'] for t in self.iou_thresholds])

        metrics_dict['mAP_BEV'] = mAP_bev
        metrics_dict['mAP_3D'] = mAP_3d

        print_log(f'\n{"="*60}', logger=logger)
        print_log(f'Summary:', logger=logger)
        print_log(f'  mAP_BEV (2D): {mAP_bev:.4f}', logger=logger)
        print_log(f'  mAP_3D:       {mAP_3d:.4f}', logger=logger)
        print_log(f'{"="*60}\n', logger=logger)

        return metrics_dict


@METRICS.register_module()
class OPV2VDistBinnedMetric(OPV2VMetric):
    """Recall per ground-truth distance bin; the distance is that of the box center from the origin in the xy plane.

    A ground-truth box is recalled if a detection of any score matches it at the BEV IoU threshold (greedy
    matching in score order as in `OPV2VMetric`). Args: dist_bins (list[float]): bin edges in meters;
    recall_iou (tuple[float]): BEV IoU thresholds. `iou_thresholds` of the parent class is not used.
    """

    def __init__(self, *args, dist_bins=None, recall_iou=(0.3, 0.5), **kwargs):
        super().__init__(*args, **kwargs)
        # bin edges in meters; boxes beyond the last edge are counted in the last bin
        self.dist_bins = dist_bins or [0, 20, 40, 51.2, 72, 100, 141]
        self.recall_iou = list(recall_iou)

    def _binned_recall(self, results, iou_thresh, use_3d, device):
        """Count matched and all ground-truth boxes per distance bin; returns two (n_bins,) int64 arrays."""
        edges = self.dist_bins
        nb = len(edges) - 1
        matched = np.zeros(nb, dtype=np.int64)
        total = np.zeros(nb, dtype=np.int64)
        for result in results:
            pred_bboxes = result['pred_bboxes']
            pred_scores = result['pred_scores']
            gt_bboxes = result['gt_bboxes']
            pred_mask = result['pred_labels'] == 0
            gt_mask = result['gt_labels'] == 0
            pred_bboxes_cls = pred_bboxes[pred_mask]
            pred_scores_cls = pred_scores[pred_mask]
            gt_bboxes_cls = gt_bboxes[gt_mask]
            if len(gt_bboxes_cls) == 0:
                continue
            dist = np.hypot(gt_bboxes_cls[:, 0], gt_bboxes_cls[:, 1])
            gt_bin = np.clip(np.digitize(dist, edges) - 1, 0, nb - 1)
            gt_hit = np.zeros(len(gt_bboxes_cls), dtype=bool)
            if len(pred_bboxes_cls) > 0:
                pred_tensor = torch.from_numpy(
                    pred_bboxes_cls[:, :7]).float().to(device)
                gt_tensor = torch.from_numpy(
                    gt_bboxes_cls[:, :7]).float().to(device)
                bev_iou = compute_bev_iou_cuda(pred_tensor, gt_tensor)
                iou_matrix = (compute_3d_iou_cuda(pred_tensor, gt_tensor,
                                                  bev_iou) if use_3d
                              else bev_iou).cpu().numpy()
                for pred_idx in np.argsort(-pred_scores_cls):
                    if gt_hit.all():
                        break
                    ious = iou_matrix[pred_idx].copy()
                    ious[gt_hit] = -1
                    best = np.argmax(ious)
                    if ious[best] >= iou_thresh:
                        gt_hit[best] = True
            for b in range(nb):
                sel = gt_bin == b
                total[b] += int(sel.sum())
                matched[b] += int((sel & gt_hit).sum())
        return matched, total

    def compute_metrics(self, results):
        """Return and log 'recall@<iou>/<bin>' for each IoU threshold and bin, and 'recall@<iou>/overall'."""
        logger: MMLogger = MMLogger.get_current_instance()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        edges = self.dist_bins
        labels = [f'{edges[i]:>5g}-{edges[i+1]:<5g}'
                  for i in range(len(edges) - 1)]
        metrics_dict = {}
        print_log('\n' + '=' * 60, logger=logger)
        print_log('OPV2V Distance-Binned RECALL (GT matched / GT total)',
                  logger=logger)
        print_log('=' * 60, logger=logger)
        for iou_thresh in self.recall_iou:
            matched, total = self._binned_recall(
                results, iou_thresh, use_3d=False, device=device)
            print_log(f'\n--- BEV IoU >= {iou_thresh} ---', logger=logger)
            print_log(f'{"dist (m)":>12} {"recall":>8} '
                      f'{"matched":>9} {"total":>8}', logger=logger)
            for b, lab in enumerate(labels):
                rec = matched[b] / total[b] if total[b] else 0.0
                print_log(f'{lab:>12} {rec:>8.3f} '
                          f'{matched[b]:>9d} {total[b]:>8d}', logger=logger)
                metrics_dict[f'recall@{iou_thresh}/{lab.strip()}'] = float(rec)
            allrec = matched.sum() / total.sum() if total.sum() else 0.0
            print_log(f'{"overall":>12} {allrec:>8.3f} '
                      f'{matched.sum():>9d} {total.sum():>8d}', logger=logger)
            metrics_dict[f'recall@{iou_thresh}/overall'] = float(allrec)
        print_log('=' * 60 + '\n', logger=logger)
        return metrics_dict

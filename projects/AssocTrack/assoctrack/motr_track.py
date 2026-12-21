"""MOTR-style tracking and motion forecasting on top of the (cooperative) BEVFusion detector.

`BEVFusionMOTRTrack` turns the detector's proposals into queries, carries them across frames as track
queries that re-attend to the fused BEV feature, and calls the motion head on the live tracks. The
track-query decoder, the container of carried track queries and the loss helpers are defined here too.
"""
import functools
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from mmengine.model import BaseModel
from mmdet3d.registry import MODELS

from .assoc_former import fourier_pe
from .temporal import QIM
from .motion_model import LearnedMotion, RASTER_GRID


@functools.lru_cache(maxsize=64)
def _load_bev_lane_png(path):
    """Read a BEV lane raster PNG as an (H, W, 3) uint8 RGB array; None if the file does not exist. Cached."""
    if not os.path.exists(path):
        return None
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)


def _bestk_motion_loss(traj, logits, gt_fut, gt_mask, curv_w=0.0):
    """Winner-takes-all motion loss: masked ADE of the closest mode plus 0.5 x cross-entropy on its index.
    traj (M, K, T, 2) and gt_fut (M, T, 2) are relative to the current position; logits (M, K); gt_mask (M, T).
    curv_w > 0 adds a smooth-L1 loss on the second differences (curvature) of the closest mode against the GT's."""
    if traj.shape[0] == 0:
        return traj.sum() * 0.0
    ade = (((traj - gt_fut[:, None]) ** 2).sum(-1) + 1e-6).sqrt()      # (M,K,T)
    ade = (ade * gt_mask[:, None]).sum(-1) / gt_mask.sum(-1).clamp(min=1)[:, None]   # (M,K)
    best = ade.argmin(1)                                               # (M,)
    ar = torch.arange(traj.shape[0], device=traj.device)
    loss = ade[ar, best].mean() + 0.5 * F.cross_entropy(logits, best)
    if curv_w > 0:
        sel = traj[ar, best]                                           # (M,T,2)
        if sel.shape[1] >= 3:
            dd_p = sel[:, 2:] - 2 * sel[:, 1:-1] + sel[:, :-2]
            dd_g = gt_fut[:, 2:] - 2 * gt_fut[:, 1:-1] + gt_fut[:, :-2]
            mm = gt_mask[:, 2:] * gt_mask[:, 1:-1] * gt_mask[:, :-2]   # all three steps valid
            l_curv = (F.smooth_l1_loss(dd_p, dd_g, reduction='none')
                      .sum(-1) * mm).sum() / mm.sum().clamp(min=1)
            loss = loss + curv_w * l_curv
            # log once that the curvature term is active
            if not getattr(_bestk_motion_loss, '_curv_logged', False):
                _bestk_motion_loss._curv_logged = True
                print(f'[MOTRTrack] motion_curv_weight={curv_w} ACTIVE: '
                      f'winner second-difference smooth-L1 (modular v15 '
                      f'block), l_curv={float(l_curv):.5f} M={sel.shape[0]} '
                      f'T={sel.shape[1]}', flush=True)
    return loss


def _lane_consistency_loss(traj, gf, gfm, mp, mk, lane_w, offroad_w, margin):
    """Lane losses for the motion head; returns a scalar (zero when there are no lanes or no term applies).
    traj (M, K, T, 2), gf (M, T, 2), gfm (M, T): forecasts, GT future and its mask, relative to the current position.
    mp (M, L, 20, 2): lane polylines relative to the track position; mk (M, L): True = padding."""
    loss = traj.sum() * 0.0
    if mp is None or mp.shape[1] == 0:
        return loss
    if lane_w > 0:
        # lane term: if the GT future follows one lane (mean distance < 1 m), pull the closest mode onto it
        with torch.no_grad():
            ade = (((traj - gf[:, None]) ** 2).sum(-1) + 1e-6).sqrt()
            best = (ade * gfm[:, None]).sum(-1).argmin(1)
            dg = (gf[:, None, :, None, :]
                  - mp[:, :, None, :, :]).norm(dim=-1)          # (M,L,T,20)
            dg = dg.masked_fill(mk[:, :, None, None], 1e6)
            dg = dg.min(-1).values                              # (M,L,T)
            dev = ((dg * gfm[:, None]).sum(-1)
                   / gfm.sum(-1)[:, None].clamp(min=1))         # (M,L)
            lane = dev.argmin(1)
            on = dev.gather(1, lane[:, None]).squeeze(1) < 1.0
        if on.any():
            ar = torch.arange(len(best), device=gf.device)
            tw = traj[ar, best]                                 # (M,T,2)
            sl = mp[ar, lane]                                   # (M,20,2)
            dp = (tw[:, :, None, :]
                  - sl[:, None, :, :]).norm(dim=-1).min(-1).values
            m_ok = gfm * (dp < 4.0) * on[:, None]               # points over 4 m from the lane are ignored
            if m_ok.sum() > 0:
                loss = loss + lane_w * (dp * m_ok).sum() / m_ok.sum()
    if offroad_w > 0:
        # off-lane hinge on every mode, only at steps where the GT itself is within `margin` of a lane
        with torch.no_grad():
            dg2 = (gf[:, None, :, None, :]
                   - mp[:, :, None, :, :]).norm(dim=-1)
            dg2 = dg2.masked_fill(mk[:, :, None, None], 1e6)
            dg2 = dg2.min(-1).values.min(1).values              # (M,T)
            gate = (dg2 < margin).float() * gfm
        if gate.sum() > 0:
            dpm = (traj[:, :, :, None, None, :]
                   - mp[:, None, None, :, :, :]).norm(dim=-1)
            dpm = dpm.masked_fill(mk[:, None, None, :, None], 1e6)
            dpm = dpm.min(-1).values.min(-1).values             # (M,K,T)
            pen = (dpm - margin).clamp(0, 3.0)
            loss = loss + offroad_w * ((pen * gate[:, None]).sum()
                                       / (gate.sum() * pen.shape[1]))
    return loss


def _yaw(pose):
    """Yaw in radians of an ego pose [x, y, z, roll, yaw, pitch] (world frame, angles in degrees)."""
    return float(np.deg2rad(pose[4]))


def _to_global_t(xy, pose):
    """(N, 2) xy in the ego frame of `pose` -> (N, 2) xy in the world frame (planar: yaw and translation only)."""
    th = _yaw(pose)
    R = xy.new_tensor([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return xy @ R.T + xy.new_tensor(pose[:2])


def _to_local_t(xy, pose):
    """(N, 2) xy in the world frame -> (N, 2) xy in the ego frame of `pose` (inverse of `_to_global_t`)."""
    th = _yaw(pose)
    R = xy.new_tensor([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    return (xy - xy.new_tensor(pose[:2])) @ R.T


class TrackQueryDecoderLayer(nn.Module):
    """Decoder layer: self-attention among all queries, cross-attention to the BEV feature, feed-forward."""

    def __init__(self, dim, heads, ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=0.0)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=0.0)
        self.lin1 = nn.Linear(dim, ff)
        self.lin2 = nn.Linear(ff, dim)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.n3 = nn.LayerNorm(dim)

    def forward(self, q, q_pe, bev, bev_pe):
        """q, q_pe (Q, D): queries and their positional encoding; bev, bev_pe (HW, D): BEV tokens of one sample."""
        qk = (q + q_pe)[:, None]                     # (Q,1,D)
        q = self.n1(q + self.self_attn(qk, qk, q[:, None])[0][:, 0])
        q2 = self.cross_attn((q + q_pe)[:, None], (bev + bev_pe)[:, None],
                             bev[:, None])[0][:, 0]
        q = self.n2(q + q2)
        q = self.n3(q + self.lin2(F.relu(self.lin1(q))))
        return q


class TrackQueryDecoder(nn.Module):
    """Refines track and detection queries on the BEV feature; predicts a box and an existence score per query."""

    def __init__(self, dim=128, layers=3, heads=4, ff=512):
        super().__init__()
        self.q_pe = nn.Linear(4 * 8, dim)            # Fourier features of the query xy -> D
        self.k_pe = nn.Linear(2, dim)                # BEV cell xy -> D
        self.layers = nn.ModuleList(
            [TrackQueryDecoderLayer(dim, heads, ff) for _ in range(layers)])
        # raw box parameters: [dx, dy, z, log_l, log_w, log_h, sin_yaw, cos_yaw]
        self.box_head = nn.Linear(dim, 8)
        self.score_head = nn.Linear(dim, 1)          # existence logit

    def forward(self, q_emb, q_ref_local, bev_kv, bev_pos):
        """q_emb (Q, D); q_ref_local (Q, 2) reference xy in meters, ego frame; bev_kv (HW, D); bev_pos (HW, 2) meters.
        Returns the refined queries (Q, D), centers (Q, 2) = reference + predicted offset, raw box parameters
        (Q, 8) = [dx, dy, z, log_l, log_w, log_h, sin_yaw, cos_yaw] and existence logits (Q,)."""
        q_pe = self.q_pe(fourier_pe(q_ref_local))
        bev_pe = self.k_pe(bev_pos)
        for lyr in self.layers:
            q_emb = lyr(q_emb, q_pe, bev_kv, bev_pe)
        box_raw = self.box_head(q_emb)
        center = q_ref_local + box_raw[:, :2]
        return q_emb, center, box_raw, self.score_head(q_emb).squeeze(-1)

    @staticmethod
    def decode_box(center, box_raw):
        """Centers (Q, 2) and raw box parameters (Q, 8) -> boxes (Q, 7) = [x, y, z, l, w, h, yaw] in the ego frame."""
        z = box_raw[:, 2:3]
        lwh = box_raw[:, 3:6].clamp(-4, 4).exp()          # log-size -> meters
        yaw = torch.atan2(box_raw[:, 6], box_raw[:, 7])[:, None]
        return torch.cat([center, z, lwh, yaw], -1)


class TrackQuerySet:
    """Track queries carried from frame to frame: embedding, reference xy in the world frame, id and miss count.

    `hits` and the `pos_hist` ring buffer (last `hist_len` world positions) are maintained by `predict()` only;
    `roll_hist` is the position history written by the training rollout. `pos` is an alias of `ref`.
    """

    def __init__(self, dim, device, max_miss=3, hist_len=1):
        self.dim, self.device, self.max_miss = dim, device, max_miss
        self.emb = torch.zeros(0, dim, device=device)
        self.ref = torch.zeros(0, 2, device=device)      # xy, world frame
        self.ids = torch.zeros(0, dtype=torch.long, device=device)
        self.gt_ids = torch.zeros(0, dtype=torch.long, device=device)   # GT object id in training, else -1
        self.miss = torch.zeros(0, dtype=torch.long, device=device)     # consecutive frames without a match
        self.hits = torch.zeros(0, dtype=torch.long, device=device)     # matched frames
        self.Kp = max(int(hist_len), 1)
        self.pos_hist = torch.zeros(0, self.Kp, 2, device=device)  # xy, world frame, oldest -> newest
        # (sin, cos) of the last decoded box yaw of each track, in the ego frame of that frame
        self.sincos = torch.zeros(0, 2, device=device)
        # training rollout: per track a list of (1, 2) world xy tensors, oldest -> newest
        self.roll_hist = []
        self._next = 0                                   # id given to the next new track

    @property
    def pos(self):
        return self.ref

    def __len__(self):
        return self.emb.shape[0]


@MODELS.register_module()
class BEVFusionMOTRTrack(BaseModel):
    """BEVFusion detector with MOTR-style track queries and a motion head, trainable end to end.

    Each frame, the detector's proposals (detection queries) and the track queries carried from the previous
    frame are refined on the fused BEV feature by `TrackQueryDecoder`, which predicts a box and an existence
    score per query; the track set is then updated (keep / birth / death). In 'loss' and 'eval_motion' modes
    the motion head forecasts every track matched to a GT object; 'predict' mode outputs the tracks of one frame.

    Args:
        bevfusion: Config of the BEVFusion detector (single-vehicle or cooperative).
        dim: Width of the query embeddings in the track decoder, the QIM and the motion head.
        det_feat_dim: Channel width of the detector head's query and BEV features.
        dec_layers: Number of track-query decoder layers.
        dec_heads: Number of attention heads in the decoder and the QIM.
        bevfusion_checkpoint: Detector checkpoint loaded into `bevfusion` (non-strict).
        freeze_perception: Freeze the detector and keep it in eval mode; if False it is trained with its own loss.
        det_score_thresh: Detection score threshold stored as an attribute; this class does not read it.
        birth_score_thresh: Inference: existence probability at which a detection query starts a new track.
        track_keep_thresh: Inference: existence probability at which a track query is kept and outputs a box.
        assoc_topk: Maximum number of detection queries per frame (the first proposals are kept).
        gt_match_dist: Maximum center distance (m) for matching queries to GT and tracks to detector boxes.
        max_miss: Inference: number of consecutive frames an unmatched track is kept (coasts) before removal.
        use_qim: Apply the query interaction module (QIM) to the track queries kept by the teacher-forced rollout.
        det_loss_weight: Weight of the detector loss when the detector is trained.
        det_bn_eval: When the detector is trained, keep its BatchNorm layers in eval mode (fixed statistics).
        fp_ratio: Training: unmatched detection queries carried as false tracks, as a ratio of the true tracks.
        random_drop: Training: probability of dropping a correctly tracked query so that it must be re-born.
        use_motion: Build the motion head (`LearnedMotion`) and add the motion loss.
        motion: Keyword arguments for `LearnedMotion` that override the defaults set here.
        motion_checkpoint: Checkpoint whose `motion.*` tensors initialize the motion head (same name and shape).
        motion_warmstart_skip: Substrings of motion-head keys that are not taken from `motion_checkpoint`.
        motion_loss_weight: Weight of the motion loss.
        past_aux_steps: If > 0, add a head that regresses this many past GT positions from the track query.
        past_aux_weight: Weight of that auxiliary L1 loss.
        motion_fut_steps: Number of forecast steps.
        motion_pos_hist_len: Number of positions Kp in the history given to the motion head (last = current).
        motion_hist_mode: How that history is built: 'tiled', 'rollout_gt' or 'cache' (see `_motion_hist`).
        motion_hist_cache: Pickle of tracker-generated position histories for `motion_hist_mode='cache'`.
        motion_use_map_data: Feed lane-map inputs to the motion head (it must be built with `use_map=True`).
        map_labels_path: Pickle of lane polylines indexed by scenario, agent and timestamp.
        map_lines_k: Number of nearest lane polylines given to each track.
        map_radius: Polylines farther than this (m) are masked; also the half side of the raster crop.
        map_dropout: Training: probability of hiding a lane polyline from a track.
        map_source: 'polyline' (lane polylines) or 'raster' (per-track crop of a BEV lane image).
        map_raster_root: Dataset root that holds `<split>/<scenario>/<agent>/<timestamp>_bev_lane.png`.
        map_raster_ppm: Pixels per meter of the lane images.
        motion_lane_weight: Weight of the lane-following loss on the closest mode (polyline maps only).
        motion_offroad_weight: Weight of the off-lane hinge loss on all modes (polyline maps only).
        motion_offroad_margin: Distance (m) to the nearest lane point beyond which the off-lane loss applies.
        motion_live_pos: Training: anchor the forecast at the decoder's predicted center instead of the GT center.
        motion_live_anchor_all: With `motion_live_pos`, shift the whole history instead of only its last point.
        motion_curv_weight: Weight of the curvature loss on the closest mode (see `_bestk_motion_loss`).
        motion_distill: If > 0, weight of the consistency loss toward a teacher forecast from the GT-derived history.
        motion_hist_noise: Training: std (m) of Gaussian noise added to the history (current point excluded).
        motion_hist_trunc: Training: probability of truncating a track's history to its newest points.
        motion_ref_checkpoint: Checkpoint of a frozen reference motion head.
        motion_ref_distill: Weight of the consistency loss toward the forecasts of that reference head.
        eval_emit_det_boxes: Inference: output the detector's boxes; ids still come from the track queries.
        eval_det_emit_thresh: Detector score threshold for the boxes output in that mode.
        data_preprocessor: Config of the data preprocessor.
        **kwargs: Accepted and ignored.
    """

    def __init__(self,
                 bevfusion: dict,
                 dim: int = 128,
                 det_feat_dim: int = 128,
                 dec_layers: int = 3,
                 dec_heads: int = 4,
                 bevfusion_checkpoint: str = None,
                 freeze_perception: bool = True,
                 det_score_thresh: float = 0.15,
                 birth_score_thresh: float = 0.5,
                 track_keep_thresh: float = 0.4,
                 assoc_topk: int = 120,
                 gt_match_dist: float = 2.0,
                 max_miss: int = 3,
                 use_qim: bool = True,
                 det_loss_weight: float = 1.0,
                 det_bn_eval: bool = False,
                 fp_ratio: float = 0.0,
                 random_drop: float = 0.0,
                 use_motion: bool = False,
                 motion: dict = None,
                 motion_checkpoint: str = None,
                 motion_warmstart_skip: tuple = (),
                 motion_loss_weight: float = 1.0,
                 past_aux_steps: int = 0,
                 past_aux_weight: float = 1.0,
                 motion_fut_steps: int = 12,
                 motion_pos_hist_len: int = 5,
                 motion_hist_mode: str = 'tiled',
                 motion_hist_cache: str = None,
                 motion_use_map_data: bool = False,
                 map_labels_path: str = ('data/opv2v/map_labels_plain.pkl'),
                 map_lines_k: int = 8,
                 map_radius: float = 30.0,
                 map_dropout: float = 0.1,
                 map_source: str = 'polyline',
                 map_raster_root: str = 'data/opv2v',
                 map_raster_ppm: float = 2.56,
                 motion_lane_weight: float = 0.0,
                 motion_offroad_weight: float = 0.0,
                 motion_offroad_margin: float = 2.5,
                 motion_live_pos: bool = False,
                 motion_live_anchor_all: bool = False,
                 motion_curv_weight: float = 0.0,
                 motion_distill: float = 0.0,
                 motion_hist_noise: float = 0.0,
                 motion_hist_trunc: float = 0.0,
                 motion_ref_checkpoint: str = None,
                 motion_ref_distill: float = 0.0,
                 eval_emit_det_boxes: bool = False,
                 eval_det_emit_thresh: float = 0.3,
                 data_preprocessor: dict = None,
                 **kwargs):
        if isinstance(data_preprocessor, dict):
            data_preprocessor = MODELS.build(data_preprocessor)
        super().__init__(data_preprocessor=data_preprocessor)
        self.bevfusion = MODELS.build(bevfusion)
        self.dim = dim
        self.decoder = TrackQueryDecoder(dim, dec_layers, dec_heads, 4 * dim)
        self.det_proj = nn.Linear(det_feat_dim, dim)  # detector query feature -> query embedding
        self.bev_proj = (nn.Linear(det_feat_dim, dim)
                         if dim != det_feat_dim else None)
        self.qim = QIM(dim, num_heads=dec_heads, feedforward_dims=4 * dim) \
            if use_qim else None
        self.use_motion = use_motion
        self.motion_loss_weight = motion_loss_weight
        self.motion_fut_steps = motion_fut_steps
        self.motion_pos_hist_len = motion_pos_hist_len
        assert motion_hist_mode in ('tiled', 'rollout_gt', 'cache'), \
            motion_hist_mode
        self.motion_hist_mode = motion_hist_mode
        self.motion_hist_cache = motion_hist_cache
        self.motion_use_map_data = motion_use_map_data
        self.map_labels_path = map_labels_path
        self.map_lines_k = map_lines_k
        self.map_radius = map_radius
        self.map_dropout = map_dropout
        assert map_source in ('polyline', 'raster'), map_source
        self.map_source = map_source
        self.map_raster_root = map_raster_root
        self.map_raster_ppm = map_raster_ppm
        self._raster_split = {}                 # scenario -> split directory (cache)
        self._raster_frames = 0                 # frames for which a lane image was requested
        self._raster_missing = 0                # ... and not found
        self.motion_lane_weight = motion_lane_weight
        self.motion_offroad_weight = motion_offroad_weight
        self.motion_offroad_margin = motion_offroad_margin
        self.motion_curv_weight = motion_curv_weight
        self.motion_live_pos = bool(motion_live_pos)
        self.motion_live_anchor_all = bool(motion_live_anchor_all)
        self.motion_distill = motion_distill
        self.motion_hist_noise = motion_hist_noise
        self.motion_hist_trunc = motion_hist_trunc
        self.motion_ref_distill = motion_ref_distill
        self.motion_ref = None                 # frozen reference motion head, if any
        self._ref_log_n = 0                    # the *_log_n counters limit the start-up log messages
        if motion_distill > 0:
            assert motion_hist_mode in ('rollout_gt', 'cache'), (
                'motion_distill needs a GT-derived teacher history (the '
                'rollout_gt construction) — tiled mode has none')
        self._distill_log_n = 0
        self._histaug_log_n = 0
        self._map_labels = None                # lane polylines, loaded on first use
        self._map_log_n = 0
        self._motion_hist_cache_data = None    # history cache, loaded on first use
        self._hist_cache_hits = 0              # cache lookups that found an entry
        self.past_aux_steps = int(past_aux_steps); self.past_aux_weight = float(past_aux_weight)
        if self.past_aux_steps > 0:            # auxiliary head: track query -> past positions
            self.past_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True),
                                           nn.Linear(dim, self.past_aux_steps * 2))
        self._hist_cache_miss = 0              # cache lookups that found none
        self._hist_cache_logged = False
        self._hist_mode_log_n = 0
        if use_motion:
            mkw = dict(dim=dim, hidden=dim, num_modes=6,
                       fut_steps=motion_fut_steps, use_decoder=True,
                       use_bev_attn=True, bev_kdim=dim)
            if motion:
                mkw.update(motion)
            if map_source == 'raster':   # the head must then use its raster map encoder
                assert mkw.get('map_source', 'raster') == 'raster', mkw
                mkw['map_source'] = 'raster'
            self.motion = LearnedMotion(**mkw)
            if motion_checkpoint:
                # warm start: load the motion.* tensors whose name and shape match
                msd = torch.load(motion_checkpoint, map_location='cpu')
                msd = msd.get('state_dict', msd)
                msd = {k[len('motion.'):]: v for k, v in msd.items()
                       if k.startswith('motion.')}
                own = self.motion.state_dict()
                take = {k: v for k, v in msd.items()
                        if k in own and own[k].shape == v.shape
                        and not any(s in k for s in motion_warmstart_skip)}
                miss = [k for k in own if k not in take]
                self.motion.load_state_dict(take, strict=False)
                print(f'[MOTRTrack] motion warm-start from {motion_checkpoint}: '
                      f'loaded {len(take)}/{len(own)} tensors; '
                      f'fresh-init {len(miss)}: {miss[:8]}'
                      f'{"..." if len(miss) > 8 else ""}', flush=True)
            if motion_ref_checkpoint and motion_ref_distill > 0:
                # frozen copy of the head, used as a consistency target in training
                self.motion_ref = LearnedMotion(**mkw)
                rsd = torch.load(motion_ref_checkpoint, map_location='cpu')
                rsd = rsd.get('state_dict', rsd)
                rsd = {k[len('motion.'):]: v for k, v in rsd.items()
                       if k.startswith('motion.')}
                self.motion_ref.load_state_dict(rsd, strict=True)
                self.motion_ref.requires_grad_(False)
                self.motion_ref.eval()
                print(f'[MOTRTrack] motion anchor from {motion_ref_checkpoint}'
                      f': {len(rsd)} tensors, frozen; motion_ref_distill='
                      f'{motion_ref_distill}', flush=True)
        else:
            self.motion = None
        self.freeze_perception = freeze_perception
        self.det_score_thresh = det_score_thresh
        self.birth_score_thresh = birth_score_thresh
        self.track_keep_thresh = track_keep_thresh
        self.assoc_topk = assoc_topk
        self.gt_match_dist = gt_match_dist
        self.max_miss = max_miss
        self.det_loss_weight = det_loss_weight
        self.det_bn_eval = det_bn_eval
        self.fp_ratio = fp_ratio
        self.random_drop = random_drop
        self.eval_emit_det_boxes = eval_emit_det_boxes
        self.eval_det_emit_thresh = eval_det_emit_thresh
        self._mem = {}                         # (scenario, agent) -> TrackQuerySet, used by predict()
        if bevfusion_checkpoint:
            sd = torch.load(bevfusion_checkpoint, map_location='cpu')
            sd = sd.get('state_dict', sd)
            miss, unexp = self.bevfusion.load_state_dict(sd, strict=False)
            print(f'[MOTRTrack] detector ckpt: {len(sd)-len(unexp)} used, '
                  f'{len(miss)} missing')
            # flag the loaded detector as initialized, or the runner's init_weights() would overwrite weights
            for m in self.bevfusion.modules():
                if hasattr(m, '_is_init'):
                    m._is_init = True
        if freeze_perception:
            for p in self.bevfusion.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        """Set the mode; a frozen detector (or, with `det_bn_eval`, its BatchNorm layers) and the reference
        motion head always stay in eval mode."""
        super().train(mode)
        if self.freeze_perception:
            self.bevfusion.eval()
        elif mode and getattr(self, 'det_bn_eval', False):
            # the detector trains, but its BatchNorm layers keep the running statistics of the checkpoint
            for m in self.bevfusion.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        if self.motion_ref is not None:
            self.motion_ref.eval()
        return self

    def _detect(self, inputs, ds):
        """Run the detector on one frame. Returns a dict with the BEV tokens `bev_kv` (HW, D) and their positions
        `bev_pos` (HW, 2) in meters, the query features `qfeat` (P, C) and, per proposal, `det_center` (P, 2),
        `det_boxes` (P, 7) and `det_scores` (P,). All coordinates are in the ego frame."""
        meta = ds.metainfo
        # partner point clouds arrive in the metainfo on the CPU; move them to the device of the ego points
        cps = meta.get('coop_points', None)
        if cps:
            dev = inputs['points'][0].device
            meta['coop_points'] = [p.to(dev) for p in cps]
        metas = [meta]
        # log once what reaches the detector (images, partner point clouds, transformation matrices)
        if not getattr(self, '_logged_input_feed', False):
            self._logged_input_feed = True
            im = inputs.get('imgs', None)
            n_coop = len(cps) if cps else 0
            n_coop_pts = (sum(int(p.shape[0]) for p in cps) if cps else 0)
            tmat = meta.get('transformation_matrix', None)
            cmask = meta.get('coop_mask', None)
            print(f'[MOTRTrack] INPUT FEED (mode={"train" if self.training else "eval"}): '
                  f'imgs={tuple(im.shape) if im is not None else None} '
                  f'detector={type(self.bevfusion).__name__} '
                  f'fuser={type(getattr(self.bevfusion, "fusion_layer", None)).__name__} '
                  f'coop_points={n_coop} slots ({n_coop_pts} pts) '
                  f'coop_mask={None if cmask is None else list(map(bool, cmask))} '
                  f'transformation_matrix='
                  f'{None if tmat is None else tuple(tmat.shape)}', flush=True)
        ctx = torch.no_grad() if self.freeze_perception else torch.enable_grad()
        with ctx:
            feats = self.bevfusion.extract_feat(inputs, metas)
            preds = self.bevfusion.bbox_head(feats, metas)
        head = self.bevfusion.bbox_head
        P = head.num_proposals
        coder = head.bbox_coder
        pd = preds[0][0]
        bev_kv = head.last_bev_kv[0].permute(1, 0)          # (HW, C=det_feat_dim)
        if self.bev_proj is not None:
            bev_kv = self.bev_proj(bev_kv)
        qfeat = head.last_query_feat[0].permute(1, 0)       # (P, C=det_feat_dim)
        osf, vs, pcr = coder.out_size_factor, coder.voxel_size, coder.pc_range
        # proposal centers of the last decoder layer, feature-map cells -> meters (as the bbox coder does)
        center = pd['center'][0, :, -P:]
        cx = center[0] * osf * vs[0] + pcr[0]
        cy = center[1] * osf * vs[1] + pcr[1]
        det_center = torch.stack([cx, cy], -1)              # (P,2) meters
        # BEV cell positions, feature-map cells -> meters
        bpos = head.last_bev_pos[0]
        bev_pos_m = torch.stack([bpos[:, 0] * osf * vs[0] + pcr[0],
                                 bpos[:, 1] * osf * vs[1] + pcr[1]], -1)
        # BEV grid size (cells along x, cells along y) and extent of the cell positions in meters
        bev_hw = (int(bpos[:, 0].max().item()) + 1,
                  int(bpos[:, 1].max().item()) + 1)
        bev_range = (float(bev_pos_m[:, 0].min()), float(bev_pos_m[:, 1].min()),
                     float(bev_pos_m[:, 0].max()), float(bev_pos_m[:, 1].max()))
        # detector boxes [x, y, z, l, w, h, yaw], decoded as the bbox coder does (z = box bottom)
        dim = pd['dim'][0, :, -P:].exp()
        z = pd['height'][0, 0, -P:] - dim[2] * 0.5
        rot = torch.atan2(pd['rot'][0, 0, -P:], pd['rot'][0, 1, -P:])
        det_boxes = torch.stack([cx, cy, z, dim[0], dim[1], dim[2], rot], -1)
        # proposal confidence: class score x initial heatmap score, maximum over classes
        dsc = pd['heatmap'][0, :, -P:].sigmoid()
        qh = pd.get('query_heatmap_score')
        if qh is not None:
            dsc = dsc * qh[0, :, -P:]
        det_scores = dsc.amax(0)                            # (P,)
        # also kept on the model: external evaluation code reads the BEV feature of the current frame
        self._cur_bev_kv, self._cur_bev_pos = bev_kv, bev_pos_m
        self._bev_hw, self._bev_range = bev_hw, bev_range
        return dict(bev_kv=bev_kv, bev_pos=bev_pos_m,
                    bev_hw=bev_hw, bev_range=bev_range, qfeat=qfeat,
                    det_center=det_center, det_boxes=det_boxes,
                    det_scores=det_scores, meta=meta,
                    feats=(None if self.freeze_perception else feats))

    @staticmethod
    def _gt_local(meta, device):
        """GT of the frame from the metainfo: centers (G, 2) and boxes (G, 7) = [x, y, z, l, w, h, yaw] in the ego
        frame, and object ids (G,)."""
        gtc = meta.get('gt_cur_centers', None)
        gtb = meta.get('gt_cur_boxes', None)
        vids = meta.get('gt_vehicle_ids', [])
        if gtc is None or len(vids) == 0:
            return (torch.zeros(0, 2, device=device), torch.zeros(0, 7, device=device),
                    torch.zeros(0, dtype=torch.long, device=device))
        c = torch.as_tensor(np.asarray(gtc, dtype=np.float32), device=device)
        b = (torch.as_tensor(np.asarray(gtb, dtype=np.float32), device=device)
             if gtb is not None else torch.zeros(len(vids), 7, device=device))
        return c, b, torch.as_tensor(list(vids), dtype=torch.long, device=device)

    @staticmethod
    def _box_reg_loss(box_raw, pred_c, gt_box):
        """L1 loss on center, z, log-size and (sin, cos) of yaw. box_raw (K, 8), pred_c (K, 2),
        gt_box (K, 7) = [x, y, z, l, w, h, yaw]."""
        lc = F.l1_loss(pred_c, gt_box[:, :2])
        lz = F.l1_loss(box_raw[:, 2], gt_box[:, 2])
        ld = F.l1_loss(box_raw[:, 3:6], gt_box[:, 3:6].clamp(min=0.1).log())
        gy = gt_box[:, 6]
        lyaw = F.l1_loss(box_raw[:, 6:8],
                         torch.stack([gy.sin(), gy.cos()], -1))
        return lc + lz + ld + lyaw

    # ---------- training over a clip ----------
    def forward(self, inputs=None, data_samples=None, mode='loss',
                inputs_queue=None, data_samples_queue=None, **kwargs):
        """Dispatch on `mode`: 'loss' (training on a clip of consecutive frames), 'predict' (track one frame) or
        'eval_motion' (teacher-forced forecasts on a clip)."""
        if mode == 'loss':
            assert inputs_queue is not None, 'train with queue_length>=2'
            return self.loss_queue(inputs_queue, data_samples_queue)
        if mode == 'predict':
            return self.predict(inputs, data_samples)
        if mode == 'eval_motion':
            return self.eval_motion_queue(inputs_queue, data_samples_queue)
        raise NotImplementedError(mode)

    def loss_queue(self, inputs_queue, data_samples_queue):
        """Losses over a clip; the track set is rolled through its frames with teacher forcing. Returns
        loss_center (box regression), loss_score (existence) and, when enabled, loss_det and loss_motion."""
        device = next(self.decoder.parameters()).device
        ts = TrackQuerySet(self.dim, device, self.max_miss)
        l_center, l_score, l_det, l_motion, n = [], [], [], [], 0
        for t, (inp, ds) in enumerate(zip(inputs_queue, data_samples_queue)):
            det = self._detect(inp, ds)
            # the detector is trained too: add its own detection loss
            if not self.freeze_perception and det['feats'] is not None \
                    and hasattr(ds, 'gt_instances_3d'):
                dl = self.bevfusion.bbox_head.loss(det['feats'], [ds])
                l_det.append(sum(v for v in dl.values() if torch.is_tensor(v)))
            pose = det['meta']['ego_pose']
            gt_local, gt_box, gt_ids = self._gt_local(det['meta'], device)
            # detection queries: at most assoc_topk proposals
            dq_emb = self.det_proj(det['qfeat'])
            dq_ref = det['det_center']
            if dq_ref.shape[0] > self.assoc_topk:
                dq_emb = dq_emb[:self.assoc_topk]; dq_ref = dq_ref[:self.assoc_topk]
            # track queries: reference from the world frame to the current ego frame
            tq_emb = ts.emb
            tq_ref = _to_local_t(ts.ref, pose) if len(ts) else ts.ref
            q_emb = torch.cat([tq_emb, dq_emb], 0)
            q_ref = torch.cat([tq_ref, dq_ref], 0)
            r_emb, pred_c, box_raw, score = self.decoder(
                q_emb, q_ref, det['bev_kv'], det['bev_pos'])
            M = len(ts)
            # targets: a GT box and an existence label for every query
            tgt_exist = score.new_zeros(score.shape)
            qi_match, gt_match = [], []           # query index -> GT row
            used_gt = set()
            gid2row = {int(g): i for i, g in enumerate(gt_ids.tolist())}
            for i in range(M):                    # a track query keeps the GT object it follows
                g = int(ts.gt_ids[i])
                if g in gid2row:
                    r = gid2row[g]; used_gt.add(r)
                    tgt_exist[i] = 1.0; qi_match.append(i); gt_match.append(r)
            rem = [r for r in range(gt_local.shape[0]) if r not in used_gt]
            if rem and dq_ref.shape[0] > 0:       # remaining GT: Hungarian matching to detection queries
                cost = torch.cdist(pred_c[M:].detach(),
                                   gt_local[rem]).cpu().numpy()
                di, gi = linear_sum_assignment(cost)
                for a, b in zip(di, gi):
                    if cost[a, b] <= self.gt_match_dist:
                        tgt_exist[M + a] = 1.0
                        qi_match.append(M + a); gt_match.append(rem[b])
            # box regression on the matched queries
            if qi_match:
                qidx = torch.tensor(qi_match, device=device)
                gidx = torch.tensor(gt_match, device=device)
                l_center.append(self._box_reg_loss(
                    box_raw[qidx], pred_c[qidx], gt_box[gidx]))
            # existence loss; positives weighted by the negative / positive ratio, clipped to [1, 20]
            n_pos = float(tgt_exist.sum()); n_neg = float(len(tgt_exist)) - n_pos
            pw = torch.tensor(min(max(n_neg / max(n_pos, 1.0), 1.0), 20.0),
                              device=device)
            l_score.append(F.binary_cross_entropy_with_logits(
                score, tgt_exist, pos_weight=pw))
            n += 1
            # teacher-forced update of the track set: survivors and births follow the GT
            self._rollout_gt(ts, r_emb, pred_c, M, dq_ref, gt_local, gt_ids,
                             pose, device, box_raw=box_raw)
            # motion loss on the updated, non-detached track queries and this frame's BEV feature
            if self.motion is not None and len(ts) > 0:
                ml = self._motion_loss(ts, det, pose, device)
                if ml is not None:
                    l_motion.append(ml)
        out = {}
        if l_center:
            out['loss_center'] = sum(l_center) / len(l_center)
        out['loss_score'] = sum(l_score) / max(len(l_score), 1)
        if not l_center:
            out['loss_center'] = score.sum() * 0.0
        if l_det:                              # only when the detector is trained
            out['loss_det'] = self.det_loss_weight * sum(l_det) / len(l_det)
        if self.motion is not None:
            z = next(p for p in self.motion.parameters()).sum() * 0.0
            out['loss_motion'] = (self.motion_loss_weight * sum(l_motion)
                                  / len(l_motion)) if l_motion else z
        return out

    def _motion_hist(self, ts, ti_t, gj_t, pos_local, meta, pose, device,
                     with_teacher=False):
        """Position history for the motion head: (M, Kp, 2) xy in the current ego frame, oldest to newest, the last
        point being the current track position; built according to `motion_hist_mode`. ti_t / gj_t (M,) are the
        track rows and their GT rows. With `with_teacher`, also returns the GT-derived history (no cache rows)."""
        Kp = self.motion_pos_hist_len
        if self.motion_hist_mode == 'tiled':
            hist = pos_local[:, None, :].repeat(1, Kp, 1)     # 'tiled': the current position, Kp times
            return (hist, hist) if with_teacher else hist
        M = pos_local.shape[0]
        # 'rollout_gt' / 'cache': start from the GT past trajectory, placed at the current track position
        gp_all = meta.get('gt_past_traj')
        gp = None if gp_all is None else np.asarray(gp_all, np.float32)
        if gp is not None and gp.size and gp.shape[1] > 0:
            gpt = torch.as_tensor(gp, device=device)[gj_t]    # (M,P,2) newest first, relative to current
            P = gpt.shape[1]
            gt_hist = torch.cat([gpt.flip(1), gpt.new_zeros(M, 1, 2)],
                                1) + pos_local[:, None, :]    # (M,P+1,2) oldest -> newest
            if P + 1 >= Kp:
                hist = gt_hist[:, P + 1 - Kp:].clone()
            else:                                # GT past shorter than Kp: repeat its oldest point
                hist = torch.cat([gt_hist[:, :1].repeat(1, Kp - P - 1, 1),
                                  gt_hist], 1)
        else:                                    # no GT past: current position repeated
            P = 0
            hist = pos_local[:, None, :].repeat(1, Kp, 1)
        # then overwrite the newest slots with the rollout positions (world -> current ego frame)
        n_roll = []
        rh_all = getattr(ts, 'roll_hist', [])
        for m, i in enumerate(ti_t.tolist()):
            rh = rh_all[i] if i < len(rh_all) else []
            L = min(len(rh), Kp)
            if L:
                hist[m, Kp - L:] = _to_local_t(torch.cat(rh[-L:], 0), pose)
            n_roll.append(L)
        # the teacher history is the GT-derived one, before any cache row replaces it
        hist_teacher = hist.clone() if with_teacher else None
        n_hit_fr = 0
        # 'cache': rows found in the tracker-history cache replace the history built above
        if self.motion_hist_mode == 'cache':
            hist, n_hit_fr = self._cache_hist_apply(
                hist, ts, ti_t, pos_local, meta)
        if self._hist_mode_log_n < 4:
            self._hist_mode_log_n += 1
            print(f'[MOTRTrack] motion_hist_mode={self.motion_hist_mode} '
                  f'ACTIVE ({self._hist_mode_log_n}/4): Kp={Kp} gt_past_P={P} '
                  f'rollout_steps={n_roll[:8]} '
                  + (f'cache_hits={n_hit_fr}/{M} '
                     if self.motion_hist_mode == 'cache' else '')
                  + f'hist_requires_grad={hist.requires_grad}', flush=True)
        return (hist, hist_teacher) if with_teacher else hist

    def _student_hist_aug(self, hist):
        """Training-time augmentation of the history (M, Kp, 2): Gaussian noise (`motion_hist_noise`) and random
        truncation (`motion_hist_trunc`). The last point (current position) is never changed; no-op in eval mode."""
        if not self.training or hist.shape[0] == 0:
            return hist
        jit_rms = 0.0
        if self.motion_hist_noise > 0:
            # per-point noise (std s) plus one offset per track (std 0.5 s); the current point stays exact
            s = self.motion_hist_noise
            noise = (torch.randn_like(hist) * s
                     + torch.randn(hist.shape[0], 1, 2,
                                   device=hist.device) * (0.5 * s))
            noise[:, -1] = 0
            hist = hist + noise
            jit_rms = float(noise.pow(2).mean().sqrt())
        n_tr = 0
        if self.motion_hist_trunc > 0:
            # keep the newest k points (2 <= k < Kp) and fill the older slots with the oldest kept point
            P1 = hist.shape[1]
            hist = hist.clone()
            for row in range(hist.shape[0]):
                if torch.rand(()) < self.motion_hist_trunc:
                    k = int(torch.randint(2, P1, ()).item())
                    hist[row, :P1 - k] = hist[row, P1 - k]
                    n_tr += 1
        if self._histaug_log_n < 4 and (self.motion_hist_noise > 0
                                        or self.motion_hist_trunc > 0):
            self._histaug_log_n += 1
            print(f'[MOTRTrack] hist-aug ACTIVE ({self._histaug_log_n}/4): '
                  f'noise={self.motion_hist_noise} (jitter rms {jit_rms:.3f} '
                  f'm, last row anchored) trunc={self.motion_hist_trunc} '
                  f'({n_tr}/{hist.shape[0]} rows truncated) '
                  f'requires_grad={hist.requires_grad}', flush=True)
        return hist

    def _get_motion_hist_cache(self):
        """Load the tracker-history cache on first use. The pickle is either {'records': {key: (hist, hits, miss)}}
        or a flat {key: hist}, with key = (scenario, agent, timestamp, GT id)."""
        if self._motion_hist_cache_data is None and self.motion_hist_cache:
            import pickle
            with open(self.motion_hist_cache, 'rb') as f:
                d = pickle.load(f)
            recs = d['records'] if isinstance(d, dict) and 'records' in d \
                else d
            self._motion_hist_cache_data = recs
            print(f'[MOTRTrack] motion hist cache loaded: {len(recs)} '
                  f'entries from {self.motion_hist_cache}', flush=True)
        return self._motion_hist_cache_data

    def _cache_hist_apply(self, hist, ts, ti_t, pos_local, meta):
        """Replace rows of the history (M, Kp, 2) by cached tracker histories, looked up by (scenario, agent,
        timestamp, GT id). A cached entry is relative to its current position, in the axes of the current ego frame,
        and is shifted to the current track position. Returns (hist, number of rows replaced)."""
        cache = self._get_motion_hist_cache()
        if cache is None:
            return hist, 0
        scen = str(meta.get('scenario', ''))
        ag = str(meta.get('agent_id', ''))
        try:
            tstamp = int(meta.get('timestamp'))
        except (TypeError, ValueError):
            tstamp = -1
        Kp = hist.shape[1]
        n_hit = 0
        for m, i in enumerate(ti_t.tolist()):
            v = cache.get((scen, ag, tstamp, int(ts.gt_ids[i])))
            h = (v[0] if isinstance(v, (tuple, list)) else v) \
                if v is not None else None
            if h is not None and h.shape[0] == Kp:
                hist[m] = (torch.as_tensor(np.asarray(h, np.float32),
                                           device=hist.device)
                           + pos_local[m][None])
                self._hist_cache_hits += 1
                n_hit += 1
            else:
                self._hist_cache_miss += 1
        tot = self._hist_cache_hits + self._hist_cache_miss
        if not self._hist_cache_logged and tot >= 5000:
            self._hist_cache_logged = True
            print(f'[MOTRTrack] motion_hist_mode=cache hit ratio: '
                  f'{self._hist_cache_hits}/{tot} = '
                  f'{self._hist_cache_hits / tot:.3f} '
                  f'(misses fall back to rollout_gt)', flush=True)
        return hist, n_hit

    def _get_map_labels(self):
        """Load the lane-polyline pickle on first use (only when `motion_use_map_data` is set)."""
        if (self.motion_use_map_data and self.map_labels_path
                and self._map_labels is None):
            import pickle
            with open(self.map_labels_path, 'rb') as f:
                self._map_labels = pickle.load(f)
            print(f'[MOTRTrack] map labels: {len(self._map_labels)} scenarios '
                  f'from {self.map_labels_path}', flush=True)
        return self._map_labels

    def build_map_inputs(self, pos_local, scenario, agent, ts, device):
        """Lane polylines around each track. pos_local (M, 2): xy in the ego frame; `ts`: frame timestamp. Returns
        map_pts (M, K, 20, 2), points relative to the track (translated only, ego-frame axes), and map_mask (M, K),
        True = padding; or (None, None) when the frame has no map."""
        ml = self._get_map_labels()
        if ml is None:
            return None, None
        try:
            fr = ml[str(scenario)][str(agent)][f'{int(ts):06d}']
        except (KeyError, TypeError, ValueError):
            return None, None
        pts = np.asarray(fr['pts'], np.float32)               # (L0,20,2)
        if len(pts) == 0 or len(pos_local) == 0:
            return None, None
        pos = np.asarray(pos_local, np.float32)               # (M,2)
        # distance from each track to the nearest point of each polyline
        d = np.linalg.norm(pts[None, :, :, :] - pos[:, None, None, :],
                           axis=-1).min(-1)                   # (M,L0)
        K = self.map_lines_k
        M = pos.shape[0]
        if self.training and self.map_dropout > 0:            # randomly hide polylines
            d = np.where(np.random.rand(*d.shape) < self.map_dropout,
                         np.inf, d)
        order = np.argsort(d, axis=1)[:, :K]                  # (M,K'), K' = min(K, L0)
        sel_d = np.take_along_axis(d, order, axis=1)          # (M,K')
        mask = np.ones((M, K), bool)
        mask[:, :order.shape[1]] = sel_d > self.map_radius    # farther than map_radius -> padding
        out = np.zeros((M, K, 20, 2), np.float32)
        out[:, :order.shape[1]] = pts[order] - pos[:, None, None, :]
        out[mask] = 0.0
        return (torch.as_tensor(out, device=device),
                torch.as_tensor(mask, device=device))

    # ---------- raster lane map (map_source='raster') ----------
    def _raster_split_of(self, scenario):
        """Split directory ('train', 'validate' or 'test') under `map_raster_root` that holds the scenario; cached."""
        sc = str(scenario)
        if sc not in self._raster_split:
            self._raster_split[sc] = next(
                (s for s in ('train', 'validate', 'test')
                 if os.path.isdir(os.path.join(self.map_raster_root, s, sc))),
                None)
        return self._raster_split[sc]

    def build_map_inputs_raster(self, pos_local, scenario, agent, ts, device):
        """Raster counterpart of `build_map_inputs`: per track a square crop of side 2 * map_radius from the frame's
        BEV lane image, centered on the track, in ego-frame axes (forward = up, +y = right). Returns map_img
        (M, 3, S, S) in [0, 1], zero outside the image or if the PNG is missing, and an all-False map_mask."""
        pos = np.asarray(pos_local, np.float32).reshape(-1, 2)
        M = pos.shape[0]
        if M == 0:
            return None, None
        ppm = self.map_raster_ppm
        h = int(round(self.map_radius * ppm))                 # half crop size in pixels
        S = 2 * h
        out = np.zeros((M, 3, S, S), np.float32)
        self._raster_frames += 1
        img = None
        sp = self._raster_split_of(scenario)
        if sp is not None:
            img = _load_bev_lane_png(os.path.join(
                self.map_raster_root, sp, str(scenario), str(agent),
                f'{int(ts):06d}_bev_lane.png'))
        if img is None:
            self._raster_missing += 1
            if self._raster_missing in (1, 100, 1000, 10000):
                print(f'[MOTRTrack] raster map PNG MISSING: '
                      f'{self._raster_missing}/{self._raster_frames} frames '
                      f'so far (fed zero crops)', flush=True)
        else:
            H, W = img.shape[:2]
            for m in range(M):
                # pixel of an ego-frame point (x, y): row = -x * ppm + H / 2, col = y * ppm + W / 2
                r0 = int(round(-pos[m, 0] * ppm + H / 2)) - h
                c0 = int(round(pos[m, 1] * ppm + W / 2)) - h
                rs, cs = max(r0, 0), max(c0, 0)
                re, ce = min(r0 + S, H), min(c0 + S, W)
                if re > rs and ce > cs:
                    out[m, :, rs - r0:re - r0, cs - c0:ce - c0] = \
                        img[rs:re, cs:ce].transpose(2, 0, 1) / 255.0
        mask = np.zeros((M, RASTER_GRID[0] * RASTER_GRID[1]), bool)   # one map token per grid cell, none padded
        return (torch.as_tensor(out, device=device),
                torch.as_tensor(mask, device=device))

    def _map_for_tracks(self, pos_local, meta, device):
        """Map inputs of the motion head for tracks at pos_local (M, 2), xy in the ego frame: (map_pts or map_img,
        map_mask), or (None, None) when map input is disabled or the frame has no map."""
        if (not self.motion_use_map_data or self.motion is None
                or not getattr(self.motion, 'use_map', False)):
            return None, None
        build = (self.build_map_inputs_raster if self.map_source == 'raster'
                 else self.build_map_inputs)
        mp, mk = build(
            pos_local.detach().cpu().numpy(), meta.get('scenario'),
            meta.get('agent_id'), meta.get('timestamp'), device)
        if self._map_log_n < 4 and mp is not None:
            self._map_log_n += 1
            print(f'[MOTRTrack] motion_use_map_data ACTIVE '
                  f'({self._map_log_n}/4): map_{"img" if self.map_source == "raster" else "pts"} {tuple(mp.shape)} '
                  f'valid_lines {int((~mk).sum())}/{mk.numel()} '
                  f'requires_grad={mp.requires_grad} '
                  f'lane_w={self.motion_lane_weight} '
                  f'offroad_w={self.motion_offroad_weight}', flush=True)
        return mp, mk

    def _motion_loss(self, ts, det, pose, device):
        """Motion loss of one frame on the tracks matched to a GT object: the head forecasts from the non-detached
        track query, the position history and the BEV feature; `_bestk_motion_loss` supervises it, plus the
        enabled auxiliary terms. Returns a scalar, or None when there is nothing to supervise."""
        meta = det['meta']
        gf_all = meta.get('gt_fut_traj')
        gm_all = meta.get('gt_fut_traj_mask')
        vids = meta.get('gt_vehicle_ids', [])
        if gf_all is None or len(vids) == 0:
            return None
        gid2row = {int(g): i for i, g in enumerate(vids)}
        ti = [i for i in range(len(ts)) if int(ts.gt_ids[i]) in gid2row]
        if not ti:
            return None
        gj = [gid2row[int(ts.gt_ids[i])] for i in ti]
        ti_t = torch.tensor(ti, device=device)
        gj_t = torch.tensor(gj, device=device)
        emb = ts.emb[ti_t]                                     # track queries, not detached
        pos_local = _to_local_t(ts.ref, pose)[ti_t]           # (M,2) ego frame
        distill = self.motion_distill > 0 and self.training
        if distill:                       # also get the GT-derived (teacher) history
            pos_hist, hist_teacher = self._motion_hist(
                ts, ti_t, gj_t, pos_local, meta, pose, device,
                with_teacher=True)
        else:
            pos_hist = self._motion_hist(ts, ti_t, gj_t, pos_local, meta,
                                         pose, device)
        pos_hist = self._student_hist_aug(pos_hist)
        gf = torch.as_tensor(np.asarray(gf_all, np.float32), device=device)[gj_t]
        if self.motion_live_pos and self.training and \
                getattr(ts, 'pred_local', None) is not None and \
                ts.pred_local.shape[0] == len(ts):
            # anchor the forecast at the decoder's predicted center (with gradient) instead of the GT center
            pl = ts.pred_local[ti_t]
            delta = (pl - pos_local).clamp(-3.0, 3.0)   # predicted - GT center, at most 3 m per axis
            # a motion head that stops its upstream gradient must not train the box regression either
            if getattr(self.motion, 'detach_upstream', False):
                delta = delta.detach()
            if self.motion_live_anchor_all:
                # shift the whole history, detached: a gradient through a zero displacement is NaN in the head
                pos_hist = pos_hist + delta.detach()[:, None, :]
                self._live_delta_g = delta
            else:
                # replace only the last history point (the current position)
                pos_hist = pos_hist.clone()
                pos_hist[:, -1] = pos_local + delta
            self._live_delta = delta.detach()
        gm = torch.as_tensor(np.asarray(gm_all, np.float32), device=device)[gj_t]
        mp, mk = self._map_for_tracks(pos_local, meta, device)
        fkw = dict(map_pts=mp, map_mask=mk, gt_fut=gf, cur_pos=pos_local,
                   bev_kv=det['bev_kv'], bev_pos=det['bev_pos'],
                   bev_hw=det.get('bev_hw'), bev_range=det.get('bev_range'))
        if self.map_source == 'raster':   # raster crops are passed as map_img
            fkw['map_img'] = fkw.pop('map_pts')
        if getattr(self.motion, 'yaw_heading', False):   # the head takes its heading from the decoded box yaw
            assert len(ts.sincos) == len(ts), (len(ts.sincos), len(ts))
            sc = ts.sincos[ti_t]
            fkw['yaw'] = torch.atan2(sc[:, 0], sc[:, 1])
        traj, logits = self.motion.forecast(emb, pos_hist, **fkw)
        # with motion_live_pos: GT future relative to the predicted center (this carries the gradient)
        if getattr(self, '_live_delta_g', None) is not None:
            gf = gf - self._live_delta_g[:, None, :]
        elif getattr(self, '_live_delta', None) is not None:
            gf = gf - (pos_hist[:, -1] - pos_local)[:, None, :]
        self._live_delta = None
        self._live_delta_g = None
        loss = _bestk_motion_loss(traj, logits, gf, gm,
                                  curv_w=self.motion_curv_weight)
        # auxiliary loss: regress the GT past positions from the track query
        if self.past_aux_steps > 0 and self.training:
            gp_all = meta.get('gt_past_traj'); gpm_all = meta.get('gt_past_traj_mask')
            if gp_all is not None and np.asarray(gp_all).size:
                gp = torch.as_tensor(np.asarray(gp_all, np.float32), device=device)[gj_t]
                S = min(self.past_aux_steps, gp.shape[1])
                tgt = gp[:, :S]                                   # (M,S,2) newest first, relative to current
                if gpm_all is not None and np.asarray(gpm_all).size:
                    valid = torch.as_tensor(np.asarray(gpm_all, np.float32), device=device)[gj_t][:, :S] > 0
                else:
                    valid = tgt.abs().sum(-1) > 0
                pred = self.past_head(emb).view(emb.shape[0], self.past_aux_steps, 2)[:, :S]
                if valid.any():
                    loss = loss + self.past_aux_weight * F.l1_loss(pred[valid], tgt[valid])
        if self.motion_ref is not None and self.training:
            # consistency with the frozen reference head, run on the same inputs
            with torch.no_grad():
                traj_r, log_r = self.motion_ref.forecast(emb, pos_hist, **fkw)
            anchor = F.smooth_l1_loss(traj, traj_r) \
                + 0.5 * F.kl_div(F.log_softmax(logits, -1),
                                 F.softmax(log_r, -1), reduction='batchmean')
            loss = loss + self.motion_ref_distill * anchor
            if self._ref_log_n < 4:
                self._ref_log_n += 1
                dr = float((traj - traj_r).norm(dim=-1).mean())
                print(f'[MOTRTrack] motion_ref_distill='
                      f'{self.motion_ref_distill} ACTIVE ({self._ref_log_n}'
                      f'/4): M={len(ti)} mean|traj-traj_ref|={dr:.3f} m '
                      f'anchor={float(anchor):.4f}', flush=True)
        lane_traj = traj
        if distill:
            # teacher branch: the same head on the GT-derived history, supervised by the same loss
            traj_t, log_t = self.motion.forecast(emb, hist_teacher, **fkw)
            loss = loss + _bestk_motion_loss(traj_t, log_t, gf, gm,
                                             curv_w=self.motion_curv_weight)
            # the first forecast (student) is pulled toward the detached teacher forecast
            consist = F.smooth_l1_loss(traj, traj_t.detach()) \
                + 0.5 * F.kl_div(F.log_softmax(logits, -1),
                                 F.softmax(log_t, -1).detach(),
                                 reduction='batchmean')
            loss = loss + self.motion_distill * consist
            # the lane losses below are then computed on the teacher forecast
            lane_traj = traj_t
            if self._distill_log_n < 4:
                self._distill_log_n += 1
                dh = float((pos_hist - hist_teacher).norm(dim=-1).mean())
                print(f'[MOTRTrack] motion_distill={self.motion_distill} '
                      f'ACTIVE ({self._distill_log_n}/4): teacher(rollout_gt'
                      f'-hist) + student(cache-hist) branches, M={len(ti)} '
                      f'mean|hist_s-hist_t|={dh:.3f} m '
                      f'consist={float(consist):.4f}', flush=True)
        # the lane losses need polylines and are skipped for raster maps
        if (mp is not None and self.map_source != 'raster'
                and (self.motion_lane_weight > 0
                     or self.motion_offroad_weight > 0)):
            loss = loss + _lane_consistency_loss(
                lane_traj, gf, gm, mp, mk, self.motion_lane_weight,
                self.motion_offroad_weight, self.motion_offroad_margin)
        return loss

    @torch.no_grad()
    def _motion_forecast_eval(self, ts, det, pose, device):
        """Forecast without loss for the tracks matched to a GT object, with the same inputs as `_motion_loss`.
        Returns traj (M, K, T, 2), the GT future (M, T, 2), its mask (M, T) and the GT ids (M,), or None."""
        meta = det['meta']
        gf_all = meta.get('gt_fut_traj')
        gm_all = meta.get('gt_fut_traj_mask')
        vids = meta.get('gt_vehicle_ids', [])
        if gf_all is None or len(vids) == 0:
            return None
        gid2row = {int(g): i for i, g in enumerate(vids)}
        ti = [i for i in range(len(ts)) if int(ts.gt_ids[i]) in gid2row]
        if not ti:
            return None
        gj = [gid2row[int(ts.gt_ids[i])] for i in ti]
        ti_t = torch.tensor(ti, device=device)
        gj_t = torch.tensor(gj, device=device)
        emb = ts.emb[ti_t]
        pos_local = _to_local_t(ts.ref, pose)[ti_t]
        # the history is built as in training (`motion_hist_mode`)
        pos_hist = self._motion_hist(ts, ti_t, gj_t, pos_local, meta, pose,
                                     device)
        gf = torch.as_tensor(np.asarray(gf_all, np.float32), device=device)[gj_t]
        gm = torch.as_tensor(np.asarray(gm_all, np.float32), device=device)[gj_t]
        mp, mk = self._map_for_tracks(pos_local, meta, device)
        fkw = dict(map_pts=mp, map_mask=mk, cur_pos=pos_local,
                   bev_kv=det['bev_kv'], bev_pos=det['bev_pos'],
                   bev_hw=det.get('bev_hw'), bev_range=det.get('bev_range'))
        if self.map_source == 'raster':   # raster crops are passed as map_img
            fkw['map_img'] = fkw.pop('map_pts')
        if getattr(self.motion, 'yaw_heading', False):   # the head takes its heading from the decoded box yaw
            assert len(ts.sincos) == len(ts), (len(ts.sincos), len(ts))
            sc = ts.sincos[ti_t]
            fkw['yaw'] = torch.atan2(sc[:, 0], sc[:, 1])
        traj, _ = self.motion.forecast(emb, pos_hist, **fkw)
        return traj, gf, gm, ts.gt_ids[ti_t]

    @torch.no_grad()
    def eval_motion_queue(self, inputs_queue, data_samples_queue):
        """Teacher-forced rollout over a clip, as in `loss_queue`, without losses. Returns one dict of numpy arrays
        per frame with forecasts: traj (M, K, T, 2), gf (M, T, 2), gfm (M, T), gids (M,) and the frame key."""
        device = next(self.decoder.parameters()).device
        ts = TrackQuerySet(self.dim, device, self.max_miss)
        collected = []
        for t, (inp, ds) in enumerate(zip(inputs_queue, data_samples_queue)):
            det = self._detect(inp, ds)
            pose = det['meta']['ego_pose']
            gt_local, gt_box, gt_ids = self._gt_local(det['meta'], device)
            dq_emb = self.det_proj(det['qfeat'])
            dq_ref = det['det_center']
            if dq_ref.shape[0] > self.assoc_topk:
                dq_emb = dq_emb[:self.assoc_topk]
                dq_ref = dq_ref[:self.assoc_topk]
            tq_ref = _to_local_t(ts.ref, pose) if len(ts) else ts.ref
            q_emb = torch.cat([ts.emb, dq_emb], 0)
            q_ref = torch.cat([tq_ref, dq_ref], 0)
            r_emb, pred_c, box_raw, score = self.decoder(
                q_emb, q_ref, det['bev_kv'], det['bev_pos'])
            M = len(ts)
            self._rollout_gt(ts, r_emb, pred_c, M, dq_ref, gt_local, gt_ids,
                             pose, device, box_raw=box_raw)
            if self.motion is not None and len(ts) > 0:
                r = self._motion_forecast_eval(ts, det, pose, device)
                if r is not None:
                    traj, gf, gfm, gids = r
                    m0 = det['meta']
                    collected.append(dict(
                        traj=traj.cpu().numpy(), gf=gf.cpu().numpy(),
                        gfm=gfm.cpu().numpy(),
                        # endpoint_rev and flip are not computed by this model (NaN)
                        endpoint_rev=np.full(traj.shape[0], np.nan),
                        flip=np.full(traj.shape[0], np.nan),
                        # identity of the records: GT ids and (scenario, agent, timestamp)
                        gids=gids.cpu().numpy(),
                        key=(str(m0.get('scenario')), str(m0.get('agent_id')),
                             int(m0.get('timestamp')))))
        return collected

    def _rollout_gt(self, ts, r_emb, pred_c, M, dq_ref, gt_local, gt_ids, pose, device,
                    box_raw=None):
        """Teacher-forced update of the track set after one frame. r_emb / pred_c / box_raw hold the M track queries
        first, then the detection queries (references dq_ref). Tracks whose GT object is still present are kept and
        each new GT object starts a track from its nearest detection query; references become GT centers (world)."""
        if box_raw is None:   # no box output given: store zeros as (sin, cos)
            box_raw = r_emb.new_zeros(r_emb.shape[0], 8)
        gid2row = {int(g): i for i, g in enumerate(gt_ids.tolist())}
        keep_emb, keep_ref, keep_ids, keep_gt = [], [], [], []
        # position history of each kept track: list of (1, 2) world xy tensors
        keep_rh, rh_old = [], getattr(ts, 'roll_hist', [])
        keep_sc = []   # (sin, cos) of the decoded box yaw
        keep_pc = []   # decoder centers, ego frame, with gradient
        aug = self.training and (self.fp_ratio > 0 or self.random_drop > 0)
        # tracks whose GT object is still present survive; false tracks (GT id < 0) are not carried on
        for i in range(M):
            g = int(ts.gt_ids[i])
            if g < 0:
                continue
            if g in gid2row:
                # augmentation: drop a correct track, so that it must be re-born from a detection query
                if aug and self.random_drop > 0 and \
                        torch.rand(1).item() < self.random_drop:
                    continue
                keep_emb.append(r_emb[i:i+1])
                keep_sc.append(box_raw[i:i+1, 6:8].detach())
                keep_pc.append(pred_c[i:i+1])
                keep_ref.append(_to_global_t(gt_local[gid2row[g]][None], pose))
                keep_ids.append(int(ts.ids[i])); keep_gt.append(g)
                keep_rh.append((rh_old[i] if i < len(rh_old) else [])
                               + [keep_ref[-1]])
        known = set(keep_gt)
        used_det = set()
        # births: each GT object without a track takes its nearest detection query, within gt_match_dist
        for r, g in enumerate(gt_ids.tolist()):
            g = int(g)
            if g in known:
                continue
            if dq_ref.shape[0] == 0:
                continue
            d = torch.cdist(gt_local[r][None], dq_ref)[0]
            a = int(d.argmin())
            if d[a] <= self.gt_match_dist:
                used_det.add(a)
                keep_emb.append(r_emb[M + a:M + a + 1])
                keep_sc.append(box_raw[M + a:M + a + 1, 6:8].detach())
                keep_pc.append(pred_c[M + a:M + a + 1])
                keep_ref.append(_to_global_t(gt_local[r][None], pose))
                keep_ids.append(ts._next); ts._next += 1; keep_gt.append(g)
                keep_rh.append([keep_ref[-1]])
        # augmentation: carry unmatched detection queries as false tracks (GT id -1) that the model must end
        if aug and self.fp_ratio > 0 and dq_ref.shape[0] > 0:
            n_fp = int(self.fp_ratio * max(len(keep_gt), 1))
            cand = [a for a in range(dq_ref.shape[0]) if a not in used_det]
            if cand and n_fp > 0:
                perm = torch.randperm(len(cand))[:n_fp].tolist()
                for a in [cand[p] for p in perm]:
                    keep_emb.append(r_emb[M + a:M + a + 1])
                    keep_sc.append(box_raw[M + a:M + a + 1, 6:8].detach())
                    keep_pc.append(pred_c[M + a:M + a + 1])
                    keep_ref.append(_to_global_t(dq_ref[a][None], pose))
                    keep_ids.append(-1); keep_gt.append(-1)
                    keep_rh.append([keep_ref[-1]])
        if keep_emb:
            ts.emb = torch.cat(keep_emb)
            ts.sincos = torch.cat(keep_sc)
            if self.qim is not None:
                # QIM update of the kept track queries; positions are given in the ego frame
                ts.emb = self.qim.interact(ts.emb, _to_local_t(torch.cat(keep_ref), pose))
            ts.pred_local = torch.cat(keep_pc) if len(keep_pc) == len(keep_ref) else None
            ts.ref = torch.cat(keep_ref)
            ts.ids = torch.tensor(keep_ids, device=device)
            ts.gt_ids = torch.tensor(keep_gt, device=device)
            ts.miss = torch.zeros(len(keep_ids), dtype=torch.long, device=device)
            Kp = max(int(self.motion_pos_hist_len or 1), 1)
            ts.roll_hist = [h[-Kp:] for h in keep_rh]
        else:
            ts.emb = ts.emb[:0]; ts.ref = ts.ref[:0]
            ts.sincos = ts.sincos[:0]
            ts.ids = ts.ids[:0]; ts.gt_ids = ts.gt_ids[:0]; ts.miss = ts.miss[:0]
            ts.roll_hist = []

    # ---------- inference ----------
    def _eval_hist_len(self):
        """Length of the position history kept by `predict()`: the attribute `pos_hist_len` if it was set on the
        model from outside, otherwise `motion_pos_hist_len`."""
        return int(getattr(self, 'pos_hist_len', 0)
                   or getattr(self, 'motion_pos_hist_len', 1) or 1)

    @staticmethod
    def _ph_push(ts, i, new_pos):
        """Append the world position new_pos (1, 2) to track i's history and drop its oldest entry -> (1, Kp, 2)."""
        return torch.cat([ts.pos_hist[i:i + 1, 1:], new_pos[:, None, :]], 1)

    @torch.no_grad()
    def predict(self, inputs, data_samples):
        """Track one frame. The track set is kept per (scenario, agent) and restarted when a new sequence begins.
        Writes `pred_track` to the data sample: track_ids (N,), boxes (N, 7) in the ego frame and scores (N,)."""
        ds = data_samples[0]; meta = ds.metainfo
        device = next(self.decoder.parameters()).device
        key = (str(meta.get('scenario', '')), str(meta.get('agent_id', '')))
        if key not in self._mem:             # new sequence: start from an empty track set
            self._mem.clear()
            self._mem[key] = TrackQuerySet(self.dim, device, self.max_miss,
                                           hist_len=self._eval_hist_len())
        ts = self._mem[key]
        det = self._detect(inputs, ds); pose = meta['ego_pose']
        dq_emb = self.det_proj(det['qfeat']); dq_ref = det['det_center']
        # with eval_emit_det_boxes all proposals are kept, so that query M + a belongs to proposal a
        if dq_ref.shape[0] > self.assoc_topk and not self.eval_emit_det_boxes:
            dq_emb = dq_emb[:self.assoc_topk]; dq_ref = dq_ref[:self.assoc_topk]
        tq_ref = _to_local_t(ts.ref, pose) if len(ts) else ts.ref
        q_emb = torch.cat([ts.emb, dq_emb], 0)
        q_ref = torch.cat([tq_ref, dq_ref], 0)
        r_emb, pred_c, box_raw, score = self.decoder(
            q_emb, q_ref, det['bev_kv'], det['bev_pos'])
        prob = score.sigmoid(); M = len(ts)
        N = dq_ref.shape[0]
        if self.eval_emit_det_boxes:   # output the detector's boxes instead
            self._predict_emit_det(ts, det, r_emb, pred_c, M, pose, ds, device,
                                   box_raw=box_raw)
            return data_samples
        out_ids, out_boxes, out_sc = [], [], []
        # every query decodes its own box, in the ego frame
        boxes_local = self.decoder.decode_box(pred_c, box_raw).cpu().numpy()
        keep_emb, keep_ref, keep_ids, keep_miss = [], [], [], []
        keep_hits, keep_ph = [], []
        keep_sc = []   # (sin, cos) of the decoded box yaw
        # track queries that still exist are kept and output their box
        for i in range(M):
            if prob[i] >= self.track_keep_thresh:
                g_ref = _to_global_t(pred_c[i][None], pose)
                keep_emb.append(r_emb[i:i+1])
                keep_sc.append(box_raw[i:i+1, 6:8].detach())
                keep_ref.append(g_ref)
                keep_ids.append(int(ts.ids[i])); keep_miss.append(0)
                keep_hits.append(int(ts.hits[i]) + 1)
                keep_ph.append(self._ph_push(ts, i, g_ref))
                out_ids.append(int(ts.ids[i])); out_boxes.append(boxes_local[i]); out_sc.append(float(prob[i]))
            elif int(ts.miss[i]) + 1 <= self.max_miss:   # coast: keep the old query and position, no output
                keep_emb.append(ts.emb[i:i+1]); keep_ref.append(ts.ref[i:i+1])
                keep_sc.append(ts.sincos[i:i+1] if len(ts.sincos) == len(ts) else box_raw[i:i+1, 6:8].detach())
                keep_ids.append(int(ts.ids[i])); keep_miss.append(int(ts.miss[i]) + 1)
                keep_hits.append(int(ts.hits[i]))
                keep_ph.append(self._ph_push(ts, i, ts.ref[i:i + 1]))
        # confident detection queries start new tracks and output their box
        for a in range(N):
            if prob[M + a] >= self.birth_score_thresh:
                nid = ts._next; ts._next += 1
                g_ref = _to_global_t(pred_c[M + a][None], pose)
                keep_emb.append(r_emb[M + a:M + a + 1])
                keep_sc.append(box_raw[M + a:M + a + 1, 6:8].detach())
                keep_ref.append(g_ref)
                keep_ids.append(nid); keep_miss.append(0)
                keep_hits.append(1)
                keep_ph.append(g_ref[:, None, :].repeat(1, ts.Kp, 1))   # history filled with the birth position
                out_ids.append(nid); out_boxes.append(boxes_local[M + a]); out_sc.append(float(prob[M + a]))
        if keep_emb:
            ts.emb = torch.cat(keep_emb); ts.ref = torch.cat(keep_ref)
            ts.sincos = torch.cat(keep_sc)
            ts.ids = torch.tensor(keep_ids, device=device)
            ts.gt_ids = torch.full((len(keep_ids),), -1, dtype=torch.long, device=device)
            ts.miss = torch.tensor(keep_miss, dtype=torch.long, device=device)
            ts.hits = torch.tensor(keep_hits, dtype=torch.long, device=device)
            ts.pos_hist = torch.cat(keep_ph)
        else:
            ts.emb = ts.emb[:0]; ts.ref = ts.ref[:0]; ts.ids = ts.ids[:0]
            ts.sincos = ts.sincos[:0]
            ts.gt_ids = ts.gt_ids[:0]; ts.miss = ts.miss[:0]
            ts.hits = ts.hits[:0]; ts.pos_hist = ts.pos_hist[:0]
        ds.pred_track = dict(
            track_ids=np.array(out_ids, dtype=np.int64),
            boxes=(np.stack(out_boxes) if out_boxes else np.zeros((0, 7), np.float32)),
            scores=np.asarray(out_sc, np.float32))
        return data_samples

    def _predict_emit_det(self, ts, det, r_emb, pred_c, M, pose, ds, device,
                          box_raw=None):
        """`predict()` variant for `eval_emit_det_boxes`: output the detector's boxes with a score of at least
        `eval_det_emit_thresh`. Each track query claims the detection nearest to its refined center (Hungarian,
        gated at `gt_match_dist`); unclaimed detections start new tracks; unmatched tracks coast."""
        if box_raw is None:
            box_raw = r_emb.new_zeros(r_emb.shape[0], 8)
        det_scores = det['det_scores']
        E = (det_scores >= self.eval_det_emit_thresh).nonzero(as_tuple=True)[0]
        det_c = det['det_center'][E]                       # (K,2) ego frame
        det_boxes = det['det_boxes'][E].cpu().numpy()      # (K,7)
        K = int(E.shape[0])
        out_ids = [-1] * K
        keep_emb, keep_ref, keep_ids, keep_miss = [], [], [], []
        keep_hits, keep_ph = [], []
        keep_sc = []   # (sin, cos) of the decoded box yaw
        matched_t, claimed = set(), set()
        if M and K:                    # tracks claim detections by center distance
            cost = torch.cdist(pred_c[:M], det_c).cpu().numpy()
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] <= self.gt_match_dist:
                    matched_t.add(int(a)); claimed.add(int(b))
                    out_ids[b] = int(ts.ids[a])
                    g_ref = _to_global_t(det_c[b][None], pose)
                    keep_emb.append(r_emb[a:a + 1])
                    keep_sc.append(box_raw[a:a + 1, 6:8].detach())
                    keep_ref.append(g_ref)
                    keep_ids.append(int(ts.ids[a])); keep_miss.append(0)
                    keep_hits.append(int(ts.hits[a]) + 1)
                    keep_ph.append(self._ph_push(ts, a, g_ref))
        for a in range(M):             # unmatched tracks coast (no output)
            if a not in matched_t and int(ts.miss[a]) + 1 <= self.max_miss:
                keep_emb.append(ts.emb[a:a + 1]); keep_ref.append(ts.ref[a:a + 1])
                keep_sc.append(ts.sincos[a:a + 1] if len(ts.sincos) == len(ts) else box_raw[a:a + 1, 6:8].detach())
                keep_ids.append(int(ts.ids[a]))
                keep_miss.append(int(ts.miss[a]) + 1)
                keep_hits.append(int(ts.hits[a]))
                keep_ph.append(self._ph_push(ts, a, ts.ref[a:a + 1]))
        for b in range(K):             # unclaimed detections start new tracks
            if b in claimed:
                continue
            nid = ts._next; ts._next += 1
            out_ids[b] = nid
            a = int(E[b])              # proposal index; M + a is the refined query of this detection
            g_ref = _to_global_t(det_c[b][None], pose)
            keep_emb.append(r_emb[M + a:M + a + 1])
            keep_sc.append(box_raw[M + a:M + a + 1, 6:8].detach())
            keep_ref.append(g_ref)
            keep_ids.append(nid); keep_miss.append(0)
            keep_hits.append(1)
            keep_ph.append(g_ref[:, None, :].repeat(1, ts.Kp, 1))
        if keep_emb:
            ts.emb = torch.cat(keep_emb); ts.ref = torch.cat(keep_ref)
            ts.sincos = torch.cat(keep_sc)
            ts.ids = torch.tensor(keep_ids, device=device)
            ts.gt_ids = torch.full((len(keep_ids),), -1, dtype=torch.long,
                                   device=device)
            ts.miss = torch.tensor(keep_miss, dtype=torch.long, device=device)
            ts.hits = torch.tensor(keep_hits, dtype=torch.long, device=device)
            ts.pos_hist = torch.cat(keep_ph)
        else:
            ts.emb = ts.emb[:0]; ts.ref = ts.ref[:0]; ts.ids = ts.ids[:0]
            ts.sincos = ts.sincos[:0]
            ts.gt_ids = ts.gt_ids[:0]; ts.miss = ts.miss[:0]
            ts.hits = ts.hits[:0]; ts.pos_hist = ts.pos_hist[:0]
        ds.pred_track = dict(
            track_ids=np.array(out_ids, dtype=np.int64),
            boxes=(det_boxes.astype(np.float32) if K
                   else np.zeros((0, 7), np.float32)),
            scores=np.ones(K, np.float32))

"""Evaluation of online tracking and motion forecasting under the unified protocol.

Runs the model frame by frame over the test sequences as an online tracker and calls the motion head on the live
tracks; by default the ground truth is used only to match and score the forecasts. Reports minADE / minFDE at 1, 3
and 5 s, coverage, EPA, MOTA and IDF1. Also holds the switches of the robustness experiments and the dump options.
"""
import argparse
import time, json, os, os.path as osp, sys
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

# set once main() has printed whether the motion head receives map inputs
_MAP_PROOF = {'done': False}

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))   # repository root
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.dataset import pseudo_collate
from mmengine.runner import load_checkpoint
from mmdet3d.registry import DATASETS, MODELS


def lp_of(info):
    """LiDAR file path of a dataset info entry."""
    return info.get('lidar_points', {}).get('lidar_path', info.get('lidar_path', ''))


def scene_key(lp):
    """LiDAR path '.../<scenario>/<agent>/<timestamp>.<ext>' -> ((scenario, agent), timestamp string)."""
    q = lp.split('/'); return (q[-3], q[-2]), q[-1].split('.')[0]


def scene_key_of(info):
    """((scenario, agent), timestamp string) of an info entry; one (scenario, agent) pair is one tracking sequence.
    The `scenario` and `agent_id` fields are used when present, because `predict()` restarts its track set when
    they change; otherwise both come from the LiDAR path. The timestamp is always the LiDAR file name."""
    k, ts = scene_key(lp_of(info))
    sc, ag = info.get('scenario'), info.get('agent_id')
    if sc not in (None, '') and ag not in (None, ''):
        k = (str(sc), str(ag))
    return k, ts


def to_local(g_xy, pose):
    """(N, 2) xy in the world frame -> (N, 2) xy in the ego frame of `pose` = [x, y, z, roll, yaw, pitch] (degrees)."""
    th = np.deg2rad(pose[4])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (np.asarray(g_xy) - np.asarray(pose[:2])) @ R


def r2(x):
    """Round to 2 decimals and return nested lists (keeps the JSON exports small)."""
    return np.round(np.asarray(x, dtype=np.float64), 2).tolist()


def to_world(l_xy, pose):
    """(N, 2) xy in the ego frame of `pose` -> (N, 2) xy in the world frame (inverse of `to_local`)."""
    th = np.deg2rad(pose[4])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return np.asarray(l_xy) @ R.T + np.asarray(pose[:2])


class _Ab3dMem:
    """Track set built from the live AB3DMOT trackers, with the fields of `TrackQuerySet` that `main()` reads.
    Positions are xy in the world frame; `emb` is all zeros because AB3DMOT has no track query."""

    def __init__(self, ids, pos, pos_hist, hits, miss, sincos, dim, device):
        import torch as _t
        self.ids = _t.tensor(ids, dtype=_t.long, device=device)
        self.pos = _t.tensor(np.asarray(pos, np.float32).reshape(-1, 2), device=device)   # (M, 2)
        self.ref = self.pos
        _ph = np.asarray(pos_hist, np.float32)
        if _ph.ndim != 3:
            _ph = _ph.reshape(len(ids), -1, 2)
        self.pos_hist = _t.tensor(_ph, device=device)                # (M, Kp, 2), oldest -> newest
        self.hits = _t.tensor(hits, dtype=_t.long, device=device)    # frames with a matched detection
        self.miss = _t.tensor(miss, dtype=_t.long, device=device)    # frames since the last match
        # (M, 2) sin and cos of the tracker's yaw
        self.sincos = _t.tensor(np.asarray(sincos, np.float32).reshape(-1, 2), device=device)
        self.emb = _t.zeros(len(ids), dim, device=device)

    def __len__(self):
        return len(self.ids)


def _ab3d_new(scene_poses):
    """New AB3DMOT tracker (the copy in the CMP repository, class 'Car') for one sequence. scene_poses: the ego
    poses of all its frames in time order, passed to the tracker as its `oxts` input."""
    import sys as _s
    _root = os.environ.get('AB3DMOT_ROOT', 'third_party/AB3DMOT')   # AB3DMOT as shipped with CMP
    for pth in (_root, osp.join(_root, 'Xinshuo_PyToolbox')):
        if pth not in _s.path:
            _s.path.insert(0, pth)
    from easydict import EasyDict as edict
    from AB3DMOT_libs.model import AB3DMOT
    from AB3DMOT_libs.utils import pose_to_transformation_matrix
    cfg = edict({'dataset': 'opv2v', 'score_threshold': -10000, 'num_hypo': 1, 'ego_com': True,
                 'vis': False, 'affi_pro': True})
    imu = np.concatenate([pose_to_transformation_matrix(np.asarray(p)[None]) for p in scene_poses], 0)
    os.makedirs('/tmp/ab3d_eval_log', exist_ok=True)
    return AB3DMOT(cfg, 'Car', calib=None, oxts=imu, img_dir=None, vis_dir=None,
                   hw={'image': (375, 1242), 'lidar': (720, 1920)},
                   log=open('/tmp/ab3d_eval_log/log.txt', 'a'), ID_init=1)


def _ab3d_step(trk, li, boxes, scores, pose, hist, Kp, dim, device, tag):
    """Feed the detections of frame `li` to AB3DMOT and return its live trackers (coasting ones included) as an
    `_Ab3dMem`. boxes (N, 7) = [x, y, z, l, w, h, yaw] in the ego frame; `hist` maps a track id to the list of its
    last Kp world positions and is updated in place."""
    n = len(boxes)
    pb = np.zeros((n, 7))   # [x, y, z, h, w, l, yaw]
    if n:
        pb[:, 0:3] = boxes[:, 0:3]; pb[:, 3] = boxes[:, 5]; pb[:, 4] = boxes[:, 4]; pb[:, 5] = boxes[:, 3]
        pb[:, 6] = boxes[:, 6]
    su = np.zeros((n, 4))   # axis-aligned extent [x_min, x_max, y_min, y_max], yaw ignored
    if n:
        su[:, 0] = boxes[:, 0] - boxes[:, 3] / 2; su[:, 1] = boxes[:, 0] + boxes[:, 3] / 2
        su[:, 2] = boxes[:, 1] - boxes[:, 4] / 2; su[:, 3] = boxes[:, 1] + boxes[:, 4] / 2
    # dets: [l, w, h, x, y, z, yaw]; info: [yaw, class 2 = car, x_min, y_min, x_max, y_max, score]
    dets = pb[:, [5, 4, 3, 0, 1, 2, 6]] if n else np.zeros((0, 7))
    info = (np.stack([pb[:, 6], np.repeat(2, n), su[:, 0], su[:, 2], su[:, 1], su[:, 3], scores], 1)
            if n else np.zeros((0, 7)))
    # every detection is passed on; cav_id -1 means that no GT object id is attached to it
    trk.track({'dets': dets, 'info': info, 'cav_id': -np.ones(n, dtype=int), 'vel': np.zeros((n, 2))}, li, tag)
    th = float(np.deg2rad(pose[4])); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ids, pos, ph, hits, miss, sc = [], [], [], [], [], []
    for t in trk.trackers:
        x = np.asarray(t.kf.x).reshape(-1)                       # Kalman state [x, y, z, yaw, l, w, h, ...]
        w = R @ np.array([x[0], x[1]]) + np.asarray(pose[:2])    # xy, ego frame -> world
        h = hist.setdefault(int(t.id), [])
        h.append(w)
        if len(h) > Kp:
            del h[:-Kp]
        seq = [h[0]] * (Kp - len(h)) + h                         # a short history repeats its oldest position
        ids.append(int(t.id)); pos.append(w); ph.append(np.stack(seq)); hits.append(int(t.hits))
        miss.append(int(t.time_since_update)); sc.append([np.sin(x[3]), np.cos(x[3])])
    if not ids:
        return _Ab3dMem([], np.zeros((0, 2)), np.zeros((0, Kp, 2)), [], [], np.zeros((0, 2)), dim, device)
    return _Ab3dMem(ids, pos, ph, hits, miss, sc, dim, device)


def main():
    """Parse the arguments, build the dataset and the model, run every sequence frame by frame, print the metrics
    and write the requested dumps."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)   # checkpoint loaded into the model built from --cfg
    ap.add_argument('--cfg', required=True)    # config of the full model (detector, tracker, motion head)
    # info file of the split to evaluate; replaces ann_file of the config's training dataset
    ap.add_argument('--test-pkl', default='opv2v_motion_infos_cmp_test.pkl')
    # ---- protocol: motion-head inputs, scored tracks, matching radius, number of sequences ----
    ap.add_argument('--pos-hist-len', type=int, default=None,
                    help='override model.pos_hist_len (A: 21 for 4x0.5s)')
    ap.add_argument('--hist-stride', type=int, default=1,
                    help='subsample the tracker history (A: 5 -> 0.5s steps)')
    ap.add_argument('--min-hits-hist', type=int, default=None,
                    help='min confirmations before a track is scored '
                         '(default: pos_hist_len — full real history)')
    ap.add_argument('--match-dist', type=float, default=2.0)   # max center distance (m) between a track and its GT
    ap.add_argument('--no-map-input', action='store_true',
                    help='withhold map_pts/map_mask at INFERENCE ONLY: the '
                         'model is still built and loaded WITH its map '
                         'modules, only the input is nulled. Use this for a '
                         'map ablation, NOT map_labels_path=None — '
                         'BEVFusionAssocTrack derives motion.use_map from '
                         'that path, so nulling it builds a different '
                         'architecture and the measured gap would include '
                         'construction differences.')
    ap.add_argument('--limit-scenes', type=int, default=0)     # keep only the first N sequences (0 = all)
    ap.add_argument('--hist-source', choices=['tracker', 'gt', 'tiled'],
                    default='tracker',
                    help='gt: feed GT past to MATCHED tracks (isolates the '
                         'history-quality effect; embedding stays tracker). '
                         'tiled: current track position tiled across the '
                         'history slots — the training input of the MOTR e2e '
                         'motion head (motr_track._motion_loss); still 100%% '
                         'tracker-derived (no GT).')
    # ---- model attributes set after the build ----
    ap.add_argument('--emit-det-boxes', action='store_true',
                    help='set model.eval_emit_det_boxes=True (MOTR recall '
                         'fix, docs/MOTR_AMOTA_AUDIT.md §7): tracks associate '
                         'to the frozen detector\'s decoded boxes')
    ap.add_argument('--det-emit-thresh', type=float, default=None,
                    help='override model.eval_det_emit_thresh')
    ap.add_argument('--freeze-perception', action='store_true',
                    help='force model.freeze_perception=True at eval (stage-3 '
                         'configs train with it False; keeps _detect under '
                         'no_grad — weights untouched)')
    # ---- test-time ablations of the motion-head inputs, and the AB3DMOT baseline tracker ----
    ap.add_argument('--emb-ablate', choices=['none', 'zero'], default='none',
                    help='zero: null the track embedding input (measures how '
                         'much the head actually uses input-1)')
    ap.add_argument('--hist-smooth', type=float, default=0.0,
                    help='EMA alpha (0=off): test-time smoothing of the '
                         'tracker history to cut its 0.45 m/step disp noise')
    ap.add_argument('--tracker', choices=['model', 'ab3dmot'], default='model',
                    help='2026-11-11 modular-vs-e2e isolation: ab3dmot = the model detects (its detection queries, '
                         'births only), CMP\'s AB3DMOT (OPV2V params, NO ground-truth filtering) tracks those boxes, '
                         'and the motion head forecasts from the AB3DMOT histories (BEV still from the frozen detector)')
    ap.add_argument('--ab3d-score', type=float, default=None,
                    help='detection score threshold fed to AB3DMOT (default: the model birth threshold)')
    ap.add_argument('--hist-noise', type=float, default=0.0,
                    help='2026-11-10: test-time i.i.d. Gaussian noise (m, per axis) added to the PAST tracker history '
                         'points (current point untouched) -- does the query compensate when history is unreliable?')
    # ---- which tracks count as live, and overrides of tracker attributes ----
    ap.add_argument('--allow-coast', type=int, default=0,
                    help='emit forecasts for coasting tracks (miss <= N); '
                         'AB3DMOT-equivalent continuity through occlusion')
    ap.add_argument('--reid-max-age', type=int, default=None,
                    help='override model.reid_max_age (dormant re-ID bank)')
    ap.add_argument('--reid-thresh', type=float, default=None)   # override model.reid_thresh
    ap.add_argument('--rescue-dist', type=float, default=None,
                    help='override model.rescue_dist (birth-suppression '
                         'position gate, m)')
    ap.add_argument('--rescue-pos-only', action='store_true',
                    help='rescued matches update position/lifecycle only, '
                         'keeping the last confident emb')
    # ---- dumps (pickle files) ----
    ap.add_argument('--dump-scored', default=None,
                    help='pickle path: per-frame eligible GT ids + scored '
                         '{gt_id: minFDE@5s} — for coverage/dropout/EPA audit')
    ap.add_argument('--dump-assoc', default=None,
                    help='pickle path: (scene, ts, gt_id, track_id) matched '
                         'pairs — the IDS/fragmentation ledger')
    ap.add_argument('--dump-hist', default=None,
                    help='pickle path: dump matched tracks\' REAL tracker '
                         'histories keyed (scenario,agent,ts,gt_id) — the '
                         'training cache for closing the input-dist gap')
    ap.add_argument('--dump-hist-rich', default=None,
                    help='pickle path: same histories as --dump-hist but '
                         'wrapped {"meta":..., "records": {key: (hist '
                         'float16 (P+1,2) rel-to-current ego-local, hits, '
                         'miss)}} — per-entry track state makes the '
                         'young-track birth-padding convention visible '
                         '(motr_track motion_hist_mode="cache" consumer)')
    ap.add_argument('--dump-per-track', default=None,
                    help='pickle path: {"meta":..., "records": {(scenario,'
                         'agent,ts,gt_vehicle_id): (ade1,fde1,ade3,fde3,'
                         'ade5,fde5)}} for every scored track — enables '
                         'same-population (intersection) ckpt comparison')
    # ---- visualization exports (JSON) ----
    ap.add_argument('--viz-out', default=None, help='playback JSON path')
    ap.add_argument('--viz-scenes', type=int, default=2)   # --viz-out covers the first N sequences
    ap.add_argument('--viz-topk', type=int, default=3)     # most likely modes per track written to --viz-out
    ap.add_argument('--dump-viz', default=None,
                    help='directory: write one scene_<scenario>-<agent>.json '
                         'per scene (world-frame playback schema: ego pose, '
                         'per-track box/pos_hist/K modes/probs/matched GT '
                         'future) + index.json')
    ap.add_argument('--dump-viz-scenes', default=None,
                    help='comma-separated "<scenario>-<agent>" keys to dump '
                         '(default: every evaluated scene)')
    # ---- subset of the sequences ----
    ap.add_argument('--shard', default=None, help='i/n: keep scenes keys[i::n] (parallel cache dumps)')
    ap.add_argument('--only-scenes', default=None,
                    help='comma-separated "<scenario>-<agent>" keys: restrict '
                         'the eval loop itself (fast targeted runs; printed '
                         'metrics then cover only these scenes)')
    # ---- sensor corruption ----
    ap.add_argument('--corrupt-lidar', default=None,
                    help='corruption name applied to ego AND partner point '
                         'clouds (e.g. fog_attenuation, beam_reduction, '
                         'point_dropout, snow, gaussian_noise, '
                         'real_pattern:dair). Independent of --corrupt-camera '
                         'so the {clean, L, C, L+C} matrix is a real 2x2.')
    ap.add_argument('--corrupt-lidar-severity', type=int, default=3)    # severity level, 1 to 5
    ap.add_argument('--corrupt-camera', default=None,
                    help='corruption name applied to ego AND partner images '
                         '(e.g. brightness_dark, motion_blur, camera_missing, '
                         'spatial_misalign, temporal_misalign)')
    ap.add_argument('--corrupt-camera-severity', type=int, default=3)   # severity level, 1 to 5
    ap.add_argument('--corrupt-partner-only', action='store_true',
                    help='apply --corrupt-lidar/--corrupt-camera to the '
                         'PARTNER loaders only; the ego stays clean')
    # ---- communication conditions; they change the partner data only ----
    ap.add_argument('--coop-delay-frames', type=int, default=0,
                    help='partner data+pose from k frames earlier '
                         '(OPV2V: k x 100 ms)')
    ap.add_argument('--coop-delay-async', action='store_true',
                    help='each partner independently delayed by a random 0..--coop-delay-frames frames (asynchronous messages)')
    ap.add_argument('--coop-drop-prob', type=float, default=0.0,
                    help='drop each partner with this probability per frame')
    ap.add_argument('--coop-pose-noise-xy', type=float, default=0.0,
                    help='Gaussian sigma (m) on the partner x,y used for '
                         'the cav->ego transform')
    ap.add_argument('--coop-pose-noise-yaw', type=float, default=0.0,
                    help='Gaussian sigma (deg) on the partner yaw')
    ap.add_argument('--coop-seed', type=int, default=0)   # seed of the random delay, drop and pose noise
    ap.add_argument('--coop-ts-step', type=int, default=None,
                    help='timestamp units per frame for --coop-delay-frames '
                         '(OPV2V 2, CooperScene 1; default: dataset value)')
    ap.add_argument('--exchange', default='',
                    help='inference-time partner payload variant: '
                         'fp16 | int8 | ds2 | topk:<keep fraction>')
    # ---- runtime measurement ----
    ap.add_argument('--timing', action='store_true',
                    help='cuda-synchronised per-frame model timing (ms)')
    args = ap.parse_args()

    init_default_scope('mmdet3d')
    cfg = Config.fromfile(args.cfg)
    # test dataset: the config's training dataset on the test info file, single frames, test pipeline
    tcfg = cfg.train_dataloader['dataset'].copy()
    # a path that exists from the working directory is used as it is, otherwise it is relative to data_root
    tcfg['ann_file'] = osp.abspath(args.test_pkl) if osp.exists(args.test_pkl) else args.test_pkl
    tcfg['queue_length'] = 1
    tcfg['test_mode'] = True
    tcfg['pipeline'] = cfg.test_pipeline
    # communication conditions (delay, dropped partners, pose noise) are options of the dataset
    v2x = {k: getattr(args, k) for k in ('coop_delay_frames', 'coop_drop_prob',
                                         'coop_pose_noise_xy',
                                         'coop_pose_noise_yaw')
           if getattr(args, k)}
    if v2x:
        v2x['coop_seed'] = args.coop_seed
        if args.coop_delay_async:
            v2x['coop_delay_random'] = True
            v2x['coop_delay_async'] = True
        if args.coop_ts_step is not None:
            v2x['coop_ts_step'] = args.coop_ts_step
        tcfg.update(v2x)
        print(f'[v2x-cond] APPLIED {v2x} (dataset type {tcfg["type"]})',
              flush=True)
    # sensor corruption: swap the loading transforms of the test pipeline for their corrupting versions
    if args.corrupt_lidar or args.corrupt_camera:
        # this import registers the Corrupt* transforms
        import projects.BEVFusion.corruptions_opv2v  # noqa: F401

        SWAP_LIDAR = {'LoadPointsFromFile': 'CorruptLoadPointsFromFileOPV2V',
                      'LoadCoopPointsFromFile': 'CorruptLoadCoopPointsFromFileOPV2V'}
        SWAP_CAM = {'BEVLoadMultiViewImageFromFiles':
                    'CorruptBEVLoadMultiViewImageFromFilesOPV2V',
                    'LoadCoopCameraData': 'CorruptLoadCoopCameraDataOPV2V'}
        pipe, applied = [], []
        for t in tcfg['pipeline']:
            t = dict(t)
            for flag, sev, table in ((args.corrupt_lidar, args.corrupt_lidar_severity, SWAP_LIDAR),
                                     (args.corrupt_camera, args.corrupt_camera_severity, SWAP_CAM)):
                if args.corrupt_partner_only and t['type'] in (
                        'LoadPointsFromFile', 'BEVLoadMultiViewImageFromFiles'):
                    continue   # these two load the ego data, which stays clean
                if flag and t['type'] in table:
                    applied.append(f"{t['type']}->{table[t['type']]}({flag} s{sev})")
                    t['type'] = table[t['type']]
                    t['corruption'] = flag
                    t['severity'] = sev
            pipe.append(t)
        tcfg['pipeline'] = pipe
        # report what was swapped; if no transform matched, the run is not corrupted
        if applied:
            print('[corrupt] APPLIED  ' + ' | '.join(applied), flush=True)
        else:
            print(f'[corrupt] *** NOTHING APPLIED *** lidar={args.corrupt_lidar} '
                  f'camera={args.corrupt_camera}: no matching transform in this '
                  f"config's test_pipeline "
                  f"({[t['type'] for t in tcfg['pipeline']]}). The number this "
                  'run produces is a CLEAN number -- do not record it as corrupted.',
                  flush=True)
    else:
        print('[corrupt] none (clean exam)', flush=True)
    print(f'[1/4] dataset ({args.test_pkl})...', flush=True)
    ds = DATASETS.build(tcfg)
    frame_ms = []   # --timing: model time per frame (ms)
    minfo = ds.metainfo.get('motion_info', {})
    dt = 1.0 / minfo.get('sample_freq_hz', 2.0)     # seconds between frames
    fut = cfg.model.get('motion_fut_steps', 12)     # T, number of forecast steps
    mile = {s: min(fut, max(1, round(s / dt))) for s in (1, 3, 5)}   # horizon in seconds -> number of steps
    print(f'  len={len(ds)}  dt={dt:.2f}s  fut={fut}  milestones={mile}',
          flush=True)

    print('[2/4] model...', flush=True)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.ckpt, map_location='cpu')
    # bandwidth limit: set the detector's simulated channel ('+' joins modes, 'mode:x' sets keep = x)
    if args.exchange:
        _modes, _keep = [], None
        for _tok in args.exchange.split('+'):
            _m, _, _k = _tok.partition(':')
            _modes.append(_m)
            if _k:
                _keep = float(_k)
        _det = getattr(model, 'bevfusion', model)
        _det.exchange_cfg = dict(mode='+'.join(_modes), keep=_keep)
        print(f'[exchange] APPLIED {_det.exchange_cfg} on {type(_det).__name__}', flush=True)
    if args.pos_hist_len is not None:
        model.pos_hist_len = args.pos_hist_len   # Kp, read by predict() when it creates a track set
    if args.reid_max_age is not None:
        model.reid_max_age = args.reid_max_age
    if args.reid_thresh is not None:
        model.reid_thresh = args.reid_thresh
    if args.rescue_dist is not None:
        model.rescue_dist = args.rescue_dist
    if args.rescue_pos_only:
        model.rescue_pos_only = True
    if args.emit_det_boxes:
        model.eval_emit_det_boxes = True
    if args.tracker == 'ab3dmot':      # AB3DMOT is fed the decoder boxes of the confident detection queries
        model.eval_emit_det_boxes = False
    if args.det_emit_thresh is not None:
        model.eval_det_emit_thresh = args.det_emit_thresh
    if args.freeze_perception:
        model.freeze_perception = True
    need = args.min_hits_hist or model.pos_hist_len   # hits a track needs before it is forecast and scored
    print(f'  pos_hist_len={model.pos_hist_len} stride={args.hist_stride} '
          f'min_hits={need}', flush=True)
    model.eval().cuda()

    print('[3/4] grouping...', flush=True)
    scenes = defaultdict(list)   # sequence (scenario, agent) -> [(timestamp, dataset index)]
    for i in range(len(ds)):
        k, ts = scene_key_of(ds.get_data_info(i))
        scenes[k].append((ts, i))
    keys = sorted(scenes)
    if args.only_scenes:
        want = set(s.strip() for s in args.only_scenes.split(',') if s.strip())
        keys = [k for k in keys if f'{k[0]}-{k[1]}' in want]
        miss = want - {f'{k[0]}-{k[1]}' for k in keys}
        if miss:
            print(f'  WARNING --only-scenes not found: {sorted(miss)}',
                  flush=True)
        print(f'  --only-scenes -> {len(keys)} scenes', flush=True)
    if args.limit_scenes:
        keys = keys[:args.limit_scenes]
    if args.shard:
        _i, _n = (int(x) for x in args.shard.split('/'))
        keys = keys[_i::_n]
        print(f'  --shard {_i}/{_n} -> {len(keys)} scenes', flush=True)
    viz_keys = set(keys[:args.viz_scenes]) if args.viz_out else set()   # sequences written to --viz-out
    dump_keys = set()                                                   # sequences written to --dump-viz
    if args.dump_viz:
        dk = (set(s.strip() for s in args.dump_viz_scenes.split(','))
              if args.dump_viz_scenes else {f'{k[0]}-{k[1]}' for k in keys})
        dump_keys = {k for k in keys if f'{k[0]}-{k[1]}' in dk}
        os.makedirs(args.dump_viz, exist_ok=True)
        print(f'  --dump-viz -> {len(dump_keys)} scenes -> {args.dump_viz}',
              flush=True)
    dump_index = []   # one entry per --dump-viz file
    viz = {'meta': {'dt': dt, 'fut_steps': fut, 'ckpt': args.ckpt,
                    'cfg': args.cfg, 'topk': args.viz_topk,
                    'hist_stride': args.hist_stride, 'protocol':
                    'tracker-past (no GT input); GT = scoring targets only'},
           'scenes': {}}

    print(f'[4/4] scoring...  (hist={args.hist_source} '
          f'emb={args.emb_ablate})', flush=True)
    ade = {s: [] for s in mile}; fde = {s: [] for s in mile}   # horizon -> minADE / minFDE of every scored track
    # tracks that are live / also have enough hits / are matched to GT / to GT with a complete future
    n_live = n_full = n_match = n_complete = 0
    n_elig_total = n_hit = n_fp_pred = 0    # EPA: eligible GT objects, hits, forecasts for tracks without GT
    hq_disp, hq_off = [], []   # tracker history against the GT past, matched tracks only
    hist_cache = {}            # (scenario, agent, ts, gt_id) -> history relative to its current point, (Tp, 2)
    hist_rich = {}             # same key -> (that history as float16, hits, miss)
    scored_log = []            # (sequence, ts, eligible GT ids, {gt_id: minFDE at 5 s})
    assoc_log = []             # (sequence, ts, gt_id, track_id) of every matched pair
    per_track = {}             # (scenario, agent, ts, gt_id) -> (ade1, fde1, ade3, fde3, ade5, fde5)
    pt_state = {}              # same key -> (track_id, hits, miss) when the forecast was made
    per_track_2hz = {}         # same key -> minADE at 1, 3 and 5 s on a 0.5 s grid
    per_track_top1 = {}        # same key -> (ADE5, FDE5, probability) of the most likely mode, p of the best mode
    # CLEAR-MOT and IDF1 accumulators: all live tracks against all GT objects, matched anew every frame
    mot = dict(gt=0, fn=0, fp=0, idsw=0, dsum=0.0, nmatch=0)
    mot_last = {}              # (sequence, gt_id) -> last matched track id
    idf_gt = defaultdict(int)  # (sequence, gt_id) -> frames present
    idf_tk = defaultdict(int)  # (sequence, track id) -> frames live
    idf_pair = defaultdict(int)  # (sequence, gt_id, track id) -> frames matched
    for kn, k in enumerate(keys):
        model._mem.clear()              # every sequence starts with an empty track set
        if args.tracker == 'ab3dmot':   # one AB3DMOT tracker per sequence, created with the poses of all its frames
            _sc = sorted(scenes[k])
            _ab3d = _ab3d_new([np.asarray(ds.get_data_info(d)['ego_pose'], np.float64) for _, d in _sc])
            _ab3d_hist, _ab3d_li = {}, 0
        frames = []                # --viz-out frames of this sequence
        dviz_frames = []           # --dump-viz frames of this sequence
        dviz_dims = {}             # track id -> (l, w, world yaw) of its last output box
        dviz_tids = set()          # track ids written to the --dump-viz file
        for ts, didx in sorted(scenes[k]):
            # ---- load the frame ----
            info = ds.get_data_info(didx)
            pose = np.asarray(info['ego_pose'], dtype=np.float64)   # [x, y, z, roll, yaw, pitch], world, degrees
            batch = pseudo_collate([ds[didx]])
            proc = model.data_preprocessor(batch, training=False)
            # ---- roll the tracker by one frame: predict() updates the track set kept in model._mem ----
            if args.timing and torch.cuda.is_available():
                torch.cuda.synchronize()
            _t0 = time.perf_counter()
            if args.tracker == 'ab3dmot':
                model._mem.clear()      # no track queries: predict() outputs the confident detection queries only
            with torch.no_grad():
                out = model(mode='predict', inputs=proc['inputs'],
                            data_samples=proc['data_samples'])
            if args.timing:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                frame_ms.append((time.perf_counter() - _t0) * 1000.0)
            mem = list(model._mem.values())[0]      # track set of this sequence (a TrackQuerySet)
            if args.tracker == 'ab3dmot':           # baseline: AB3DMOT tracks the output boxes instead
                _pt = out[0].pred_track
                _bx = np.asarray(_pt['boxes'], np.float64).reshape(-1, 7)
                _scr = np.asarray(_pt['scores'], np.float64).reshape(-1)
                if args.ab3d_score is not None:
                    _keep = _scr >= args.ab3d_score; _bx, _scr = _bx[_keep], _scr[_keep]
                mem = _ab3d_step(_ab3d, _ab3d_li, _bx, _scr, pose, _ab3d_hist, model._eval_hist_len(),
                                 model.dim, next(model.parameters()).device, f'{k[0]}-{k[1]}_{ts}')
                _ab3d_li += 1
            # ---- ground truth of the frame, read from the info entry; xy in the ego frame ----
            gtc = np.asarray(info.get('gt_cur_centers',
                                      np.zeros((0, 2))), np.float32)        # (N, 2) current centers
            gtf = np.asarray(info.get('gt_fut_traj',
                                      np.zeros((0, fut, 2))), np.float32)   # (N, T, 2) offsets from the center
            gtm = np.asarray(info.get('gt_fut_traj_mask',
                                      np.zeros((0, fut))), np.float32)      # (N, T), nonzero = valid step
            gtp = np.asarray(info.get('gt_past_traj',
                                      np.zeros((0, 0, 2))), np.float32)     # (N, P, 2) offsets, newest first
            vids = list(info.get('gt_vehicle_ids', []))                     # GT object ids
            # eligible objects: the future is valid at all T steps
            elig = [int(vids[g]) for g in range(min(len(gtm), len(vids)))
                    if gtm[g].all()]
            n_elig_total += len(elig)
            fr_scored = {}      # gt_id -> minFDE at 5 s of the forecast it received in this frame
            th_ego = float(np.deg2rad(pose[4]))
            # frame records of the two visualization exports: --dump-viz (world frame) and --viz-out (ego frame)
            dfr = {'t': int(ts),
                   'ego': [round(float(pose[0]), 2), round(float(pose[1]), 2),
                           round(th_ego, 3)],
                   'agents': []} if k in dump_keys else None
            fr = {'t': int(ts), 'ego': r2([pose[0], pose[1], pose[4]]),
                  'gtb': r2(np.asarray(info.get('gt_cur_boxes',
                            np.zeros((0, 7))))[:, [0, 1, 6, 3, 4]])
                  if len(np.asarray(info.get('gt_cur_boxes',
                                             np.zeros((0, 7))))) else [],
                  'trk': []}
            # ---- tracking metrics: all live tracks against all GT objects of the frame ----
            sc_key = f'{k[0]}-{k[1]}'
            n_gt_fr = min(len(gtc), len(vids))
            mot['gt'] += n_gt_fr
            for g in range(n_gt_fr):
                idf_gt[(sc_key, int(vids[g]))] += 1
            live_ids, tl = [], None
            if len(mem) > 0:
                lm = (mem.miss <= args.allow_coast)     # live: at most allow_coast consecutive missed frames
                li = lm.nonzero().squeeze(1)
                live_ids = [int(mem.ids[i]) for i in li]
                for tid in live_ids:
                    idf_tk[(sc_key, tid)] += 1
                if len(li) > 0:
                    tl = to_local(mem.pos[li].cpu().numpy(), pose)   # track positions, world -> ego frame
            n_m_fr = 0
            if tl is not None and n_gt_fr > 0:
                # greedy matching by center distance, closest tracks first, each GT object at most once
                dmt = np.linalg.norm(tl[:, None] - gtc[None, :n_gt_fr],
                                     axis=-1)
                for m in np.argsort(dmt.min(1)):
                    g = int(dmt[m].argmin())
                    if dmt[m, g] <= args.match_dist:
                        gid, tid = int(vids[g]), live_ids[m]
                        mot['dsum'] += float(dmt[m, g]); mot['nmatch'] += 1
                        n_m_fr += 1
                        idf_pair[(sc_key, gid, tid)] += 1
                        lk = (sc_key, gid)
                        if lk in mot_last and mot_last[lk] != tid:   # ID switch
                            mot['idsw'] += 1
                        mot_last[lk] = tid
                        dmt[:, g] = 1e9
            mot['fn'] += n_gt_fr - n_m_fr
            mot['fp'] += len(live_ids) - n_m_fr
            # ---- motion-head inputs for the M tracks that are live and have at least `need` hits ----
            if len(mem) > 0:
                live = (mem.miss <= args.allow_coast)
                full = (mem.hits >= need)
                n_live += int(live.sum()); n_full += int((live & full).sum())
                ti = (live & full).nonzero().squeeze(1)      # rows of these M tracks in the track set
                if len(ti) > 0:
                    # position history kept by the tracker, world -> current ego frame
                    ph = mem.pos_hist[ti].cpu().numpy()      # (M, Kp, 2) world, oldest -> newest
                    M, Kp = ph.shape[0], ph.shape[1]
                    loc = to_local(ph.reshape(-1, 2), pose).reshape(M, Kp, 2)
                    # keep every hist_stride-th point, counted back from the current one
                    idx = list(range(Kp - 1, -1, -args.hist_stride))[::-1]
                    hist_np = loc[:, idx]                    # (M, Tp, 2), last row = current position
                    if args.hist_noise > 0:                  # Gaussian noise on all points but the current one
                        # seeded by sequence and timestamp, so that repeated runs draw the same noise
                        import zlib; _rng = np.random.default_rng(zlib.crc32(f'{k}|{int(ts)}'.encode()))
                        hist_np = hist_np.copy()
                        hist_np[:, :-1] += _rng.normal(0.0, args.hist_noise, hist_np[:, :-1].shape).astype(hist_np.dtype)
                    if args.hist_smooth > 0:                 # exponential moving average along time
                        a = args.hist_smooth
                        for i in range(1, hist_np.shape[1]):
                            hist_np[:, i] = (a * hist_np[:, i]
                                             + (1 - a) * hist_np[:, i - 1])
                    trk_loc = to_local(mem.pos[ti].cpu().numpy(), pose)   # (M, 2) current positions, ego frame
                    if args.dump_hist_rich or args.dump_per_track:
                        hh = mem.hits[ti].cpu().numpy()   # hits and misses of each track, stored in the dumps
                        mm_ = mem.miss[ti].cpu().numpy()
                    # ---- match the M tracks to GT centers: greedy, closest first, within match_dist ----
                    gi = np.full(M, -1)                   # GT row of each track, -1 = no match
                    if len(gtc) > 0:
                        d = np.linalg.norm(
                            trk_loc[:, None] - gtc[None], axis=-1)
                        for m in np.argsort(d.min(1)):
                            g = d[m].argmin()
                            if d[m, g] <= args.match_dist:
                                gi[m] = g; d[:, g] = 1e9
                    # GT past of the matched tracks; it is used only where its length P + 1 equals Tp
                    if gtp.shape[1] > 0:
                        for m in range(M):
                            g = gi[m]
                            if g < 0:
                                continue
                            gh = np.concatenate(
                                [gtp[g][::-1], np.zeros((1, 2), np.float32)])   # oldest -> newest, ends at (0, 0)
                            if gh.shape[0] == hist_np.shape[1]:
                                # tracker history against the GT past: step displacement error, position offset
                                td = np.diff(hist_np[m], axis=0)
                                gd = np.diff(gh, axis=0)
                                hq_disp.append(float(np.linalg.norm(
                                    td - gd, axis=-1).mean()))
                                hq_off.append(float(np.linalg.norm(
                                    trk_loc[m] - gtc[g])))
                                # training cache: the tracker history relative to its current point, per GT object
                                if (args.dump_hist or args.dump_hist_rich) \
                                        and g < len(vids):
                                    hk = (k[0], k[1], int(ts), int(vids[g]))
                                    rel = hist_np[m] - hist_np[m][-1]
                                    if args.dump_hist:
                                        hist_cache[hk] = rel.astype(np.float32)
                                    if args.dump_hist_rich:
                                        hist_rich[hk] = (rel.astype(np.float16),
                                                         int(hh[m]),
                                                         int(mm_[m]))
                                if args.hist_source == 'gt':
                                    hist_np[m] = gh
                    if args.hist_source == 'tiled':
                        # the current position repeated Tp times: a history without motion
                        hist_np = np.repeat(trk_loc[:, None, :].astype(
                            hist_np.dtype), hist_np.shape[1], axis=1)
                    hist = torch.as_tensor(hist_np, dtype=torch.float32,
                                           device=mem.emb.device)
                    emb_in = mem.emb[ti]                     # (M, D) track queries
                    if args.emb_ablate == 'zero':
                        emb_in = torch.zeros_like(emb_in)
                    mp = mk2 = mpw = mkw = None
                    # lane inputs: only if the head has a map branch and the model is set to feed map data
                    _map_built = (getattr(model.motion, 'use_map', False)
                                  and hasattr(model, 'build_map_inputs')
                                  and getattr(model, 'motion_use_map_data',
                                              True))
                    # map_source 'raster': per-track crops of a BEV lane image instead of lane polylines
                    _raster = getattr(model, 'map_source', 'polyline') == 'raster'
                    if _map_built and not args.no_map_input:
                        mp, mk2 = (model.build_map_inputs_raster if _raster
                                   else model.build_map_inputs)(
                            trk_loc, k[0], k[1], ts, mem.emb.device)
                        # second, wider set of lane polylines, for models that define map_lines_k_wide
                        if getattr(model, 'map_lines_k_wide', 0) > 0:
                            mpw, mkw = model._map_wide_for(
                                trk_loc, {'scenario': k[0], 'agent_id': k[1],
                                          'timestamp': ts}, mem.emb.device)
                    # print once whether the map branch receives inputs: off, withheld, empty, or fed (with shapes)
                    if not _MAP_PROOF['done']:
                        _MAP_PROOF['done'] = True
                        if not _map_built:
                            why = ('motion.use_map=False' if not getattr(
                                model.motion, 'use_map', False)
                                else 'motion_use_map_data=False')
                            print(f'[eval] map input: OFF ({why}) -- the map '
                                  f'branch will NOT execute this run',
                                  flush=True)
                        elif args.no_map_input:
                            print('[eval] map input: WITHHELD by '
                                  '--no-map-input (model built WITH map '
                                  'modules; inference-only ablation)',
                                  flush=True)
                        elif mp is None:
                            print('[eval] map input: FED but EMPTY for the '
                                  f'first scored frame (scenario={k[0]} '
                                  f'agent={k[1]} ts={ts}) -- build_map_inputs '
                                  'returned None; check map coverage',
                                  flush=True)
                        else:
                            nvalid = int((~mk2).sum()) if mk2 is not None \
                                else -1
                            print(f'[eval] map input: FED  '
                                  f'{"map_img" if _raster else "map_pts"}='
                                  f'{tuple(mp.shape)} valid_lines={nvalid}'
                                  + (f' wide={tuple(mpw.shape)}'
                                     if mpw is not None else ''), flush=True)
                    # (M, 2) current positions, ego frame: where the head samples the BEV feature around each track
                    cur_pos_t = torch.as_tensor(
                        trk_loc, dtype=torch.float32, device=mem.emb.device)
                    _mkw = {'map_img': mp} if _raster else {'map_pts': mp}
                    if getattr(model.motion, 'yaw_heading', False):
                        # heading input: yaw of each track's last decoded box, in radians
                        assert len(mem.sincos) == len(mem.emb), (len(mem.sincos), len(mem.emb))
                        sc = mem.sincos[ti]
                        _mkw['yaw'] = torch.atan2(sc[:, 0], sc[:, 1])
                    # ---- forecast: K modes per track from the query, the history, the lanes and the BEV feature ----
                    with torch.no_grad():
                        traj, logits = model.motion.forecast(
                            emb_in, hist, map_mask=mk2, **_mkw,
                            map_pts_wide=mpw, map_mask_wide=mkw,
                            cur_pos=cur_pos_t,
                            # fused BEV feature of this frame and its grid, stored on the model by predict()
                            bev_kv=getattr(model, '_cur_bev_kv', None),
                            bev_pos=getattr(model, '_cur_bev_pos', None),
                            bev_hw=getattr(model, '_bev_hw', None),
                            bev_range=getattr(model, '_bev_range', None))
                    probs = F.softmax(logits, 1).cpu().numpy()   # (M, K) mode probabilities
                    traj = traj.cpu().numpy()                # (M, K, T, 2) offsets from the current position
                    pred_abs = trk_loc[:, None, None] + traj  # (M, K, T, 2) xy in the current ego frame
                    # ---- accumulate the motion metrics: each forecast is scored against its matched GT object ----
                    for m in range(M):
                        g = gi[m]
                        if g < 0:
                            n_fp_pred += 1     # false-positive forecast: the track has no GT object
                        if g >= 0:
                            n_match += 1
                            if g < len(vids):
                                assoc_log.append(
                                    (f'{k[0]}-{k[1]}', int(ts),
                                     int(vids[g]), int(mem.ids[ti[m]])))
                            if gtm[g].all():                 # scored only if the GT future is complete
                                n_complete += 1
                                gt_abs = gtc[g] + gtf[g]     # (T, 2) GT future, ego frame
                                err = np.linalg.norm(
                                    pred_abs[m] - gt_abs[None], axis=-1)   # (K, T) displacement errors
                                # minADE / minFDE: minimum over the K modes of the mean / last error up to n steps
                                for s, n in mile.items():
                                    ade[s].append(err[:, :n].mean(1).min())
                                    fde[s].append(err[:, n - 1].min())
                                if err[:, mile[5] - 1].min() <= 2.0:   # EPA hit: minFDE at 5 s within 2 m
                                    n_hit += 1
                                if g < len(vids):
                                    fr_scored[int(vids[g])] = float(
                                        err[:, mile[5] - 1].min())
                                    if args.dump_per_track:
                                        pk = (k[0], k[1], int(ts),
                                              int(vids[g]))
                                        per_track[pk] = tuple(
                                            float(v) for n_ in mile.values()
                                            for v in
                                            (err[:, :n_].mean(1).min(),
                                             err[:, n_ - 1].min()))
                                        pt_state[pk] = (int(mem.ids[ti[m]]),
                                                        int(hh[m]),
                                                        int(mm_[m]))
                                        s2 = max(1, round(0.5 / dt))     # frames per 0.5 s
                                        j1 = int(probs[m].argmax())      # most likely mode
                                        jb = int(err[:, mile[5] - 1].argmin())   # mode with the best FDE at 5 s
                                        per_track_top1[pk] = (
                                            float(err[j1, :mile[5]].mean()),
                                            float(err[j1, mile[5] - 1]),
                                            float(probs[m, j1]), float(probs[m, jb]))
                                        # minADE over the steps at multiples of 0.5 s only (a 2 Hz time grid)
                                        per_track_2hz[pk] = tuple(
                                            float(err[:, s2 - 1:n_:s2]
                                                  .mean(1).min())
                                            for n_ in mile.values())
                    if k in viz_keys:
                        # --viz-out: tracks with an output box in this frame, top modes and GT future (ego frame)
                        pt = out[0].pred_track
                        id2box = {int(pt['track_ids'][j]): pt['boxes'][j]
                                  for j in range(len(pt['track_ids']))
                                  if pt['track_ids'][j] >= 0}
                        order = np.argsort(-probs, axis=1)
                        for m in range(M):
                            tid = int(mem.ids[ti[m]])
                            if tid not in id2box:
                                continue
                            topm = order[m, :args.viz_topk]
                            g = gi[m]
                            fr['trk'].append({
                                'id': tid,
                                'b': r2(id2box[tid][:7]),
                                'p': r2(pred_abs[m, topm]),
                                'mp': r2(probs[m, topm]),
                                'gt': r2(gtc[g] + gtf[g]) if (
                                    g >= 0 and gtm[g].all()) else None})
                    if dfr is not None:
                        # --dump-viz: all K modes, the position history and the GT future, in the world frame
                        pt = out[0].pred_track
                        id2box = {int(pt['track_ids'][j]): pt['boxes'][j]
                                  for j in range(len(pt['track_ids']))
                                  if pt['track_ids'][j] >= 0}
                        pos_w = mem.pos[ti].cpu().numpy()      # (M, 2) world
                        Kk, Tt = pred_abs.shape[1], pred_abs.shape[2]
                        pred_w = to_world(
                            pred_abs.reshape(-1, 2), pose).reshape(
                                M, Kk, Tt, 2)
                        for m in range(M):
                            tid = int(mem.ids[ti[m]])
                            if tid in id2box:                  # the track has an output box in this frame
                                b = id2box[tid]
                                yw = float(b[6]) + th_ego      # yaw, ego frame -> world
                                yw = (yw + np.pi) % (2 * np.pi) - np.pi
                                dviz_dims[tid] = (float(b[3]), float(b[4]), yw)
                            if tid not in dviz_dims:
                                continue    # no box seen yet for this track
                            ln, wd, yw = dviz_dims[tid]        # a coasting track keeps its last size and yaw
                            g = gi[m]
                            gt_id = int(vids[g]) if 0 <= g < len(vids) else None
                            gt_fut = (r2(to_world(gtc[g] + gtf[g], pose))
                                      if g >= 0 and gtm[g].all() else None)
                            dviz_tids.add(tid)
                            dfr['agents'].append({
                                'id': tid, 'gt_id': gt_id,
                                'box': [round(float(pos_w[m, 0]), 2),
                                        round(float(pos_w[m, 1]), 2),
                                        round(ln, 2), round(wd, 2),
                                        round(yw, 3)],
                                'hist': r2(ph[m]),             # (Kp, 2) world
                                'modes': r2(pred_w[m]),        # (K, T, 2) world
                                'probs': [round(float(p), 3)
                                          for p in probs[m]],
                                'gt_fut': gt_fut})             # (T, 2) world, or None
            if dfr is not None:
                dviz_frames.append(dfr)
            if args.dump_scored:
                scored_log.append((f'{k[0]}-{k[1]}', int(ts), elig, fr_scored))
            if k in viz_keys:
                frames.append(fr)
        if k in viz_keys:
            viz['scenes'][f'{k[0]}-{k[1]}'] = frames
        if k in dump_keys:      # write the --dump-viz file of this sequence
            sname = f'{k[0]}-{k[1]}'
            sp = osp.join(args.dump_viz, f'scene_{sname}.json')
            with open(sp, 'w') as f:
                json.dump({'scene': sname, 'frames': dviz_frames}, f,
                          separators=(',', ':'))
            na = sum(len(fr_['agents']) for fr_ in dviz_frames)
            dump_index.append({'scene': sname,
                               'file': osp.basename(sp),
                               'frames': len(dviz_frames),
                               'tracks': len(dviz_tids),
                               'agent_frames': na,
                               'size_bytes': os.path.getsize(sp)})
            print(f'  dump-viz -> {sp} ({os.path.getsize(sp)//1024} KB, '
                  f'{len(dviz_frames)} frames, {len(dviz_tids)} tracks)',
                  flush=True)
        print(f'  [{kn+1}/{len(keys)}] {k[0]}-{k[1]}  '
              f'scored={len(ade[1])}', flush=True)
    # ---- metrics over all sequences ----
    if n_elig_total:
        cov = len(ade[5]) / n_elig_total                   # share of eligible GT objects that received a forecast
        epa = (n_hit - 0.5 * n_fp_pred) / n_elig_total     # hits minus half the false-positive forecasts
        print(f'coverage: {len(ade[5])}/{n_elig_total} = {cov:.3f} | '
              f'EPA(2m, alpha=0.5): {epa:.4f} '
              f'(hits={n_hit}, fp_pred={n_fp_pred})', flush=True)

    print(f'\ncoverage: live={n_live} with_full_hist={n_full} '
          f'matched<= {args.match_dist}m={n_match} complete_fut={n_complete}',
          flush=True)
    if frame_ms:
        arr = np.asarray(frame_ms[20:] if len(frame_ms) > 40 else frame_ms)   # drop 20 warm-up frames
        print(f'timing: model ms/frame mean={arr.mean():.1f} '
              f'median={np.median(arr):.1f} p95={np.percentile(arr, 95):.1f} '
              f'(n={len(arr)}, warm-up excluded)', flush=True)
    # detector statistics: size of the BEV feature one agent transmits, and the simulated channel
    det = getattr(model, 'bevfusion', None)
    pay = getattr(det, 'payload_stats', None) if det is not None else None
    if pay:
        print(f'payload: exchanged BEV per partner per frame = {pay}', flush=True)
    ex = getattr(det, 'exchange_stats', None) if det is not None else None
    if ex:
        print(f'exchange: {ex}', flush=True)
    # dataset counters of the simulated communication conditions
    cs = getattr(ds, 'cond_stats', None)
    if cs and any(v for k, v in cs.items() if k != 'partners'):
        print(f'v2x-cond stats: {cs}', flush=True)
    if hq_disp:
        print(f'tracker-history quality (n={len(hq_disp)}): per-step '
              f'displacement err={np.mean(hq_disp):.5f} m (train jitter 0.2) '
              f'| anchor offset={np.mean(hq_off):.5f} m', flush=True)
    # identity of the forecast tracks, per GT object: track-id changes (IDS) and time gaps (fragments)
    per_gt = defaultdict(list)
    for sc, ts, gid, tid in assoc_log:
        per_gt[(sc, gid)].append((ts, tid))
    n_ids = n_frag = 0
    for v in per_gt.values():
        v.sort()
        n_ids += sum(1 for a, b in zip(v, v[1:]) if a[1] != b[1])
        n_frag += sum(1 for a, b in zip(v, v[1:]) if b[0] - a[0] > 2)   # gap of more than 2 timestamp units
    if per_gt:
        print(f'identity: gt-vehicles={len(per_gt)}  IDS={n_ids} '
              f'({n_ids/len(per_gt):.2f}/veh)  fragments={n_frag} '
              f'({n_frag/len(per_gt):.2f}/veh)', flush=True)
    if mot['gt'] > 0:
        # IDF1: per sequence, Hungarian assignment of GT ids to track ids that maximizes the matched frames
        by_scene = defaultdict(list)
        for (sc, gid, tid), n in idf_pair.items():
            by_scene[sc].append((gid, tid, n))
        idtp = 0
        for sc, triples in by_scene.items():
            gids = sorted({g for g, _, _ in triples})
            tids = sorted({t for _, t, _ in triples})
            C = np.zeros((len(gids), len(tids)))
            gi_ = {g: i for i, g in enumerate(gids)}
            ti_ = {t: i for i, t in enumerate(tids)}
            for g, t, n in triples:
                C[gi_[g], ti_[t]] = n
            ri, ci = linear_sum_assignment(-C)
            idtp += int(C[ri, ci].sum())
        tot_gt = sum(idf_gt.values())
        tot_tk = sum(idf_tk.values())
        idf1 = 2 * idtp / max(1, tot_gt + tot_tk)
        mota = 1 - (mot['fn'] + mot['fp'] + mot['idsw']) / mot['gt']
        motp = mot['dsum'] / max(1, mot['nmatch'])   # mean center distance of the matches (m)
        print(f"MOT({args.match_dist:g} m): MOTA={mota*100:.1f}%  "
              f"MOTP={motp:.3f} m  IDF1={idf1*100:.1f}%  "
              f"IDSW={mot['idsw']}  FP={mot['fp']}  FN={mot['fn']}  "
              f"GT={mot['gt']}", flush=True)
    print(f'\n==== PIPELINE minADE/minFDE (hist={args.hist_source} '
          f'emb={args.emb_ablate}, K=6, complete-future-only)  '
          f'ckpt={osp.basename(args.ckpt)} ====')
    print(f'{"horizon":>8} | {"minADE":>8} | {"minFDE":>8} | {"n":>7}')
    for s in mile:
        # NaN records are excluded from the mean and their number is printed
        a_arr = np.asarray(ade[s], dtype=float) if ade[s] else np.zeros(0)
        f_arr = np.asarray(fde[s], dtype=float) if fde[s] else np.zeros(0)
        n_bad = int(np.isnan(a_arr).sum()) if a_arr.size else 0
        a = float(np.nanmean(a_arr)) if a_arr.size and n_bad < a_arr.size else float('nan')
        f = float(np.nanmean(f_arr)) if f_arr.size and n_bad < f_arr.size else float('nan')
        tag = f'  (nan records excluded: {n_bad})' if n_bad else ''
        print(f'{s:>6}s  | {a:>8.3f} | {f:>8.3f} | {len(ade[s]):>7}{tag}')
    if getattr(model, '_raster_frames', 0):   # raster map source: lane images that were not found
        print(f'[eval] raster map PNGs: {model._raster_missing} MISSING of '
              f'{model._raster_frames} frames requested (missing -> zero '
              f'crops)', flush=True)
    # ---- write the index of the --dump-viz files and the requested dumps ----
    if args.dump_viz:
        idx = {'meta': {'ckpt': args.ckpt, 'cfg': args.cfg,
                        'test_pkl': args.test_pkl, 'dt': dt,
                        'fut_steps': fut, 'pos_hist_len':
                        int(model.pos_hist_len),
                        'hist_source': args.hist_source,
                        'allow_coast': args.allow_coast,
                        'coords': 'world frame; yaw radians; positions '
                                  'rounded 2 dp, yaw 3 dp',
                        'schema': '{scene, frames:[{t, ego:[x,y,yaw], '
                                  'agents:[{id, gt_id, box:[x,y,l,w,yaw], '
                                  'hist:[[x,y]xP], modes:[[[x,y]xT]xK], '
                                  'probs:[K], gt_fut:[[x,y]xT]|null}]}]}'},
               'scenes': dump_index}
        with open(osp.join(args.dump_viz, 'index.json'), 'w') as f:
            json.dump(idx, f, indent=1)
        print(f'dump-viz index -> {osp.join(args.dump_viz, "index.json")} '
              f'({len(dump_index)} scenes)', flush=True)
    if args.viz_out:
        os.makedirs(osp.dirname(args.viz_out) or '.', exist_ok=True)
        with open(args.viz_out, 'w') as f:
            json.dump(viz, f, separators=(',', ':'))
        print(f'viz -> {args.viz_out} '
              f'({os.path.getsize(args.viz_out)//1024} KB)', flush=True)
    if args.dump_scored:
        import pickle
        os.makedirs(osp.dirname(args.dump_scored) or '.', exist_ok=True)
        with open(args.dump_scored, 'wb') as f:
            pickle.dump(scored_log, f)
        print(f'scored log -> {args.dump_scored} '
              f'({len(scored_log)} frames)', flush=True)
    if args.dump_assoc:
        import pickle
        os.makedirs(osp.dirname(args.dump_assoc) or '.', exist_ok=True)
        with open(args.dump_assoc, 'wb') as f:
            pickle.dump(assoc_log, f)
        print(f'assoc log -> {args.dump_assoc} '
              f'({len(assoc_log)} pairs)', flush=True)
    if args.dump_per_track:
        import pickle
        os.makedirs(osp.dirname(args.dump_per_track) or '.', exist_ok=True)
        with open(args.dump_per_track, 'wb') as f:
            pickle.dump({'meta': {'ckpt': args.ckpt, 'cfg': args.cfg,
                                  'test_pkl': args.test_pkl,
                                  'hist_source': args.hist_source,
                                  'order': ('ade1', 'fde1', 'ade3', 'fde3',
                                            'ade5', 'fde5'),
                                  'n_elig_total': n_elig_total,
                                  'n_hit': n_hit, 'n_fp_pred': n_fp_pred,
                                  'state_order': ('track_id', 'hits',
                                                  'miss'),
                                  'min_hits_hist': need,
                                  'allow_coast': args.allow_coast,
                                  'pos_hist_len': int(model.pos_hist_len)},
                         'records': per_track,
                         'records_2hz': per_track_2hz,
                         'order_2hz': ('ade1', 'ade3', 'ade5'),
                         'state': pt_state,
                         'records_top1': per_track_top1,
                         'order_top1': ('ade5', 'fde5', 'p_max', 'p_best')}, f)
        print(f'per-track dump -> {args.dump_per_track} '
              f'({len(per_track)} records)', flush=True)
    if args.dump_hist:
        import pickle
        os.makedirs(osp.dirname(args.dump_hist) or '.', exist_ok=True)
        with open(args.dump_hist, 'wb') as f:
            pickle.dump(hist_cache, f)
        print(f'hist cache -> {args.dump_hist} ({len(hist_cache)} entries, '
              f'{os.path.getsize(args.dump_hist)//1024} KB)', flush=True)
    if args.dump_hist_rich:
        import pickle
        os.makedirs(osp.dirname(args.dump_hist_rich) or '.', exist_ok=True)
        with open(args.dump_hist_rich, 'wb') as f:
            pickle.dump({'meta': {'ckpt': args.ckpt, 'cfg': args.cfg,
                                  'test_pkl': args.test_pkl,
                                  'pos_hist_len': int(
                                      getattr(model, 'pos_hist_len', 0)
                                      or getattr(model, 'motion_pos_hist_len',
                                                 0)),
                                  'min_hits_hist': need,
                                  'allow_coast': args.allow_coast,
                                  'emit_det_boxes': args.emit_det_boxes,
                                  'frame': ('ego-local rel-to-current, '
                                            'oldest-first, last row = (0,0)'),
                                  'value': '(hist float16 (P+1,2), hits, miss)'},
                         'records': hist_rich}, f)
        print(f'rich hist cache -> {args.dump_hist_rich} '
              f'({len(hist_rich)} entries, '
              f'{os.path.getsize(args.dump_hist_rich)//1024} KB)', flush=True)


if __name__ == '__main__':
    main()

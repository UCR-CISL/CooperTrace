# Copyright (c) 2026. Test-time sensor corruptions for the OPV2V sweep.
"""Loader wrappers that corrupt the sensor data of the ego and of its partners, and training augmentations.

`Corrupt*OPV2V` wrap the point-cloud and camera loaders of this repository and apply one corruption of
`corruptions.py` at test time, with 64 LiDAR beams for beam_reduction. The module adds the LiDAR corruptions
sector_occlusion, lidar_missing and real_pattern:<target>, and augmentations that corrupt training samples at
random (`TrainCorruptionAug`, `ModalityCorruptionAug` and loaders that apply real_pattern)."""

import os

import numpy as np

from mmcv.transforms import BaseTransform
from mmdet3d.datasets.transforms import LoadPointsFromFile
from mmdet3d.registry import TRANSFORMS
from projects.BEVFusion.bevfusion.coop_transforms import (LoadCoopCameraData,
                                                          LoadCoopPointsFromFile
                                                          )
from projects.BEVFusion.bevfusion.loading import BEVLoadMultiViewImageFromFiles
from projects.BEVFusion.corruptions import (_BEAM_KEEP_EVERY,
                                            CAMERA_CORRUPTIONS,
                                            LIDAR_CORRUPTIONS,
                                            PRELOAD_CAMERA_CORRUPTIONS,
                                            CorruptLoadPointsFromFile, _check,
                                            _rng, corrupt_image,
                                            corrupt_points, keep_rings,
                                            preload_camera_corrupt)

# set the environment variable CORRUPT_DEBUG=1 to print what is applied to each sample
_DEBUG = os.environ.get('CORRUPT_DEBUG', '0') == '1'

_N_BEAMS_OPV2V = 64  # the simulated OPV2V LiDAR has 64 beams, elevation from -25 to +2 degrees

# ---------------------------------------------------------------------------
# real_pattern: thin a cloud until its distribution over range matches that of a real dataset
# ---------------------------------------------------------------------------
# range bands in the xy plane, in meters; the last one holds everything beyond 100 m
RING_EDGES = np.array(
    [0., 10., 20., 30., 40., 50., 60., 70., 80., 90., 100., np.inf])
# mean percentage of the points of a cloud that fall into each band, per dataset
RANGE_PROFILES = {
    # the OPV2V clouds themselves, for reference
    'opv2v': [60.351, 22.865, 6.949, 3.252, 1.991, 1.358, 0.884, 0.701,
              0.499, 0.461, 0.689],
    'cooperscene': [38.765, 31.075, 15.448, 6.958, 4.191, 1.592, 1.224,
                    0.487, 0.204, 0.055, 0.000],
    'v2v4real': [18.615, 26.886, 19.181, 11.643, 7.064, 4.988, 3.491,
                 2.375, 1.953, 1.462, 2.341],
    'dair': [18.006, 28.378, 18.611, 10.824, 6.486, 4.346, 3.318, 2.611,
             2.021, 1.544, 3.855],
}

# real_pattern:<target>: thin range bands to the profile of <target>; severity is ignored (0: off)
REAL_PATTERN_TARGETS = ('cooperscene', 'v2v4real', 'dair')
_EXTRA_LIDAR_OPV2V = ('sector_occlusion', 'lidar_missing')
LIDAR_CORRUPTIONS_OPV2V = tuple(LIDAR_CORRUPTIONS) + _EXTRA_LIDAR_OPV2V + tuple(
    f'real_pattern:{t}' for t in REAL_PATTERN_TARGETS)


def _real_pattern_target(corruption):
    """Target of a real_pattern name: 'real_pattern:dair' -> 'dair', 'real_pattern' -> 'cooperscene', else ''."""
    if not str(corruption).startswith('real_pattern'):
        return ''
    _, _, target = str(corruption).partition(':')
    return target or 'cooperscene'


def _check_opv2v(corruption, severity, allowed):
    """`corruptions._check`, extended to real_pattern:<target>, sector_occlusion and lidar_missing."""
    target = _real_pattern_target(corruption)
    if target:
        if target not in REAL_PATTERN_TARGETS:
            raise ValueError(f'real_pattern target {target!r} not in '
                             f'{REAL_PATTERN_TARGETS}')
        return
    if corruption in _EXTRA_LIDAR_OPV2V:   # sector_occlusion, lidar_missing
        if not 1 <= int(severity) <= 5:
            raise ValueError(f'{corruption} severity must be 1-5, '
                             f'got {severity}')
        return
    _check(corruption, severity, allowed)


def ring_index(arr):
    """Range band 0..10 of every point, (P,) int64: position of its xy range in `RING_EDGES`."""
    rho = np.hypot(arr[:, 0], arr[:, 1])
    return np.searchsorted(RING_EDGES[1:-1], rho, side='right')


def real_pattern_resample(arr, rng, target='cooperscene', profile=None):
    """Drop points of a (P, C) cloud until the share of points in each range band is proportional to `profile`.
    As many points as possible are kept: one band keeps all of its points, the others are subsampled at random.
    `profile` (11 percentages) defaults to `RANGE_PROFILES[target]`."""
    if profile is None:
        profile = RANGE_PROFILES[target]
    t = np.asarray(profile, dtype=np.float64)
    if len(t) != len(RING_EDGES) - 1:
        raise ValueError(f'profile must have {len(RING_EDGES) - 1} rings')
    if len(arr) == 0:
        return arr
    ring = ring_index(arr)
    n = np.bincount(ring, minlength=len(t)).astype(np.float64)
    avail = (n > 0) & (t > 0)
    if not avail.any():
        return arr[:0]
    scale = (n[avail] / t[avail]).min()
    keep = np.minimum(np.rint(t * scale), n).astype(np.int64)
    keep[~avail] = 0
    mask = np.zeros(len(arr), dtype=bool)
    for r in np.nonzero(keep)[0]:
        idx = np.nonzero(ring == r)[0]
        if keep[r] >= len(idx):
            mask[idx] = True
        else:
            mask[rng.choice(idx, size=keep[r], replace=False)] = True
    return arr[mask]


@TRANSFORMS.register_module()
class RealPatternResample(BaseTransform):
    """Resample `results['points']` to the range profile of a real dataset (see `real_pattern_resample`).

    `target` is a key of `RANGE_PROFILES`; `profile` gives the 11 band percentages directly instead. The random
    generator is seeded per sample, as in `CorruptLoadPointsFromFileOPV2V` with 'real_pattern:<target>'.
    """

    def __init__(self, target='cooperscene', profile=None):
        if profile is None and target not in RANGE_PROFILES:
            raise ValueError(f'unknown target {target!r}')
        self.target = target
        self.profile = profile

    def transform(self, results):
        pts = results['points']
        arr = pts.tensor.numpy()
        path = (results.get('lidar_points', {}).get('lidar_path')
                or results.get('lidar_path')
                or results.get('sample_idx', ''))
        rng = _rng(path, 'ego', f'real_pattern:{self.target}', 1)
        new = real_pattern_resample(arr, rng, self.target, self.profile)
        results['points'] = pts.__class__(
            new, points_dim=new.shape[1], attribute_dims=pts.attribute_dims)
        results['num_pts_feats'] = new.shape[1]
        if _DEBUG:
            print(f'[real_pattern] {self.target}: {len(arr)} -> {len(new)} '
                  f'pts ({os.path.basename(str(path))})', flush=True)
        return results


@TRANSFORMS.register_module()
class TrainRealPatternAugLoadPointsFromFileOPV2V(LoadPointsFromFile):
    """LoadPointsFromFile that randomly resamples the ego cloud to a real range profile (training augmentation).

    With probability `clean_prob` the cloud is left as loaded; otherwise it is resampled to the profile of a
    target drawn uniformly from `targets` (keys of `RANGE_PROFILES`). The draws differ from run to run.
    """

    def __init__(self, clean_prob=0.25, targets=REAL_PATTERN_TARGETS,
                 **kwargs):
        super().__init__(**kwargs)
        for t in targets:
            if t not in RANGE_PROFILES:
                raise ValueError(f'unknown target {t!r}, not in '
                                 f'{sorted(RANGE_PROFILES)}')
        self.clean_prob = float(clean_prob)
        self.targets = tuple(targets)
        self._rng = None
        self._rng_pid = None

    def _train_rng(self):
        """Random generator of the current process, seeded from OS entropy at its first use in that process.

        A generator made in `__init__` would be copied into every dataloader worker and repeat the same draws."""
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            self._rng = np.random.default_rng()
            self._rng_pid = pid
        return self._rng

    def transform(self, results):
        results = super().transform(results)
        rng = self._train_rng()
        pts = results['points']
        if rng.random() < self.clean_prob:
            if _DEBUG:
                print(f'[realaug] clean: {len(pts)} -> {len(pts)} pts',
                      flush=True)
            return results
        target = self.targets[int(rng.integers(len(self.targets)))]
        arr = pts.tensor.numpy()
        new = real_pattern_resample(arr, rng, target)
        results['points'] = pts.__class__(
            new, points_dim=new.shape[1], attribute_dims=pts.attribute_dims)
        results['num_pts_feats'] = new.shape[1]
        if _DEBUG:
            print(f'[realaug] {target}: {len(arr)} -> {len(new)} pts',
                  flush=True)
        return results


def _worker_rng(obj):
    """Random generator stored on `obj`, one per process, seeded from OS entropy at its first use in a process.

    A generator made in `__init__` would be copied into every dataloader worker and repeat the same draws."""
    pid = os.getpid()
    if getattr(obj, '_aug_rng', None) is None or obj._aug_rng_pid != pid:
        obj._aug_rng = np.random.default_rng()
        obj._aug_rng_pid = pid
    return obj._aug_rng


@TRANSFORMS.register_module()
class TrainDairPatternAugLoadPointsFromFileOPV2V(
        TrainRealPatternAugLoadPointsFromFileOPV2V):
    """TrainRealPatternAugLoadPointsFromFileOPV2V with the target fixed to 'dair'."""

    def __init__(self, clean_prob=0.25, **kwargs):
        kwargs.pop('targets', None)  # the target is fixed; a `targets` argument is dropped
        super().__init__(clean_prob=clean_prob, targets=('dair',), **kwargs)


@TRANSFORMS.register_module()
class TrainDairPatternAugLoadCoopPointsFromFileOPV2V(LoadCoopPointsFromFile):
    """LoadCoopPointsFromFile that randomly resamples the partner clouds to a real range profile.

    Training augmentation: each partner cloud is left as loaded with probability `clean_prob` and is otherwise
    resampled to the profile of `target`, in its own sensor frame. The draws differ from run to run.
    """

    def __init__(self, clean_prob=0.25, target='dair', **kwargs):
        super().__init__(**kwargs)
        if target not in RANGE_PROFILES:
            raise ValueError(f'unknown target {target!r}, not in '
                             f'{sorted(RANGE_PROFILES)}')
        self.clean_prob = float(clean_prob)
        self.target = target

    def _load_points(self, pts_path):
        pts = super()._load_points(pts_path)
        rng = _worker_rng(self)
        if len(pts) == 0 or rng.random() < self.clean_prob:
            if _DEBUG:
                print(f'[dairaug coop] clean: {len(pts)} pts '
                      f'({os.path.basename(str(pts_path))})', flush=True)
            return pts
        arr = np.array(pts, dtype=np.float32, copy=True)
        new = real_pattern_resample(arr, rng, self.target)
        if _DEBUG:
            print(f'[dairaug coop] {self.target}: {len(arr)} -> {len(new)} '
                  f'pts ({os.path.basename(str(pts_path))})', flush=True)
        return new


def _ring_index_opv2v(arr):
    """Beam index of every point, (P,) int64, inferred from the elevation angle; `arr` is (P, >=3), sensor frame.

    The elevation range found in this cloud is divided into `_N_BEAMS_OPV2V` uniform bins."""
    rho = np.hypot(arr[:, 0], arr[:, 1])
    elev = np.arctan2(arr[:, 2], np.maximum(rho, 1e-6))
    lo, hi = float(elev.min()), float(elev.max())
    width = max((hi - lo) / _N_BEAMS_OPV2V, 1e-9)
    return np.minimum(((elev - lo) / width).astype(np.int64),
                      _N_BEAMS_OPV2V - 1)


# sector_occlusion: remove the points inside a wedge of random azimuth; severity sets its width.
_SECTOR_DEG = {1: 60.0, 2: 75.0, 3: 90.0, 4: 105.0, 5: 120.0}
# lidar_missing: keep only a small random fraction of the points; severity sets the kept fraction.
_KEEP_FRAC = {1: 0.10, 2: 0.05, 3: 0.03, 4: 0.02, 5: 0.01}


def sector_occlusion_points(arr, severity, rng):
    """Remove the points whose azimuth is inside a wedge of `_SECTOR_DEG[severity]` degrees.

    The direction of the wedge is drawn uniformly; `arr` is (P, >=2) in the sensor frame."""
    width = np.deg2rad(_SECTOR_DEG[int(severity)])
    centre = float(rng.random()) * 2.0 * np.pi
    bearing = np.arctan2(arr[:, 1], arr[:, 0])
    delta = np.abs(np.angle(np.exp(1j * (bearing - centre))))
    return arr[delta > width / 2.0]


def lidar_missing_points(arr, severity, rng):
    """Keep every point with probability `_KEEP_FRAC[severity]`."""
    keep = _KEEP_FRAC[int(severity)]
    return arr[rng.random(len(arr)) < keep]


def corrupt_points_opv2v(arr, corruption, severity, rng):
    """`corruptions.corrupt_points` plus the corruptions of this module, with 64 beams for beam_reduction.

    `arr` is a (P, >=4) array of x, y, z, intensity in the frame of its own sensor."""
    severity = int(severity)
    target = _real_pattern_target(corruption)
    if target and severity > 0 and len(arr) > 0:
        arr = np.array(arr, dtype=np.float32, copy=True)
        return real_pattern_resample(arr, rng, target)
    if corruption == 'sector_occlusion' and severity > 0 and len(arr) > 0:
        return sector_occlusion_points(
            np.array(arr, dtype=np.float32, copy=True), severity, rng)
    if corruption == 'lidar_missing' and severity > 0 and len(arr) > 0:
        return lidar_missing_points(
            np.array(arr, dtype=np.float32, copy=True), severity, rng)
    if (corruption == 'beam_reduction' and severity > 0 and len(arr) > 0):
        k = _BEAM_KEEP_EVERY[severity]
        arr = np.array(arr, dtype=np.float32, copy=True)
        ring = _ring_index_opv2v(arr)
        offset = int(rng.integers(k))  # first beam to keep, drawn per sample
        return keep_rings(arr, ring, k, offset)
    return corrupt_points(arr, corruption, severity, rng)


@TRANSFORMS.register_module()
class CorruptLoadPointsFromFileOPV2V(CorruptLoadPointsFromFile):
    """LoadPointsFromFile that corrupts the ego point cloud after loading, with `corrupt_points_opv2v`.

    Args:
        corruption (str): one of LIDAR_CORRUPTIONS_OPV2V; '' turns the corruption off.
        severity (int): 1 to 5; 0 turns the corruption off.
    """

    def __init__(self, corruption='', severity=0, **kwargs):
        # the parent is initialized with the corruption off; the name is checked below
        super().__init__(**kwargs)
        _check_opv2v(corruption, severity, LIDAR_CORRUPTIONS)
        self.corruption = corruption
        self.severity = int(severity)

    def transform(self, results):
        # run the plain loader, not the transform of the parent class (which has its own beam model)
        results = super(CorruptLoadPointsFromFile, self).transform(results)
        if self.corruption in ('', None) or self.severity == 0:
            return results
        pts = results['points']
        arr = pts.tensor.numpy()
        path = (results.get('lidar_points', {}).get('lidar_path')
                or results.get('lidar_path')
                or results.get('sample_idx', ''))
        rng = _rng(path, 'ego', self.corruption, self.severity)
        new = corrupt_points_opv2v(arr, self.corruption, self.severity, rng)
        results['points'] = pts.__class__(
            new, points_dim=new.shape[1], attribute_dims=pts.attribute_dims)
        results['num_pts_feats'] = new.shape[1]
        if _DEBUG:
            print(f'[corrupt] ego {self.corruption} s{self.severity}: '
                  f'{len(arr)} -> {len(new)} pts '
                  f'({os.path.basename(str(path))})', flush=True)
        return results


@TRANSFORMS.register_module()
class CorruptLoadCoopPointsFromFileOPV2V(LoadCoopPointsFromFile):
    """LoadCoopPointsFromFile that corrupts the point cloud of every partner (same arguments as the ego wrapper).

    The corruption is applied in `_load_points`, while a cloud is still in its own sensor frame, whether or not
    `proj_first` moves it into the ego frame afterwards. The random generator is seeded by the path of the cloud.
    """

    def __init__(self, corruption='', severity=0, **kwargs):
        super().__init__(**kwargs)
        _check_opv2v(corruption, severity, LIDAR_CORRUPTIONS)
        self.corruption = corruption
        self.severity = int(severity)

    def _load_points(self, pts_path):
        pts = super()._load_points(pts_path)
        if self.corruption in ('', None) or self.severity == 0:
            return pts
        rng = _rng(pts_path, 'coop', self.corruption, self.severity)
        new = corrupt_points_opv2v(pts, self.corruption, self.severity, rng)
        if _DEBUG:
            print(f'[corrupt] coop {self.corruption} s{self.severity}: '
                  f'{len(pts)} -> {len(new)} pts '
                  f'({os.path.basename(str(pts_path))})', flush=True)
        return new


@TRANSFORMS.register_module()
class CorruptBEVLoadMultiViewImageFromFilesOPV2V(BEVLoadMultiViewImageFromFiles
                                                 ):
    """BEVLoadMultiViewImageFromFiles that corrupts the ego camera images (one of CAMERA_CORRUPTIONS).

    Pixel corruptions are applied to the loaded full-resolution images, before the image augmentation.
    spatial_misalign and temporal_misalign change `lidar2cam` / `img_path` in `results['images']` before loading.
    """

    _FRAME_STRIDE = 2  # OPV2V file names advance by 2 from one 10 Hz frame to the next

    def __init__(self, corruption='', severity=0, **kwargs):
        super().__init__(**kwargs)
        _check(corruption, severity, CAMERA_CORRUPTIONS)
        self.corruption = corruption
        self.severity = int(severity)

    def transform(self, results):
        if (self.corruption in PRELOAD_CAMERA_CORRUPTIONS
                and self.severity > 0):
            seed_base = (results.get('lidar_points', {}).get('lidar_path')
                         or results.get('lidar_path')
                         or results.get('sample_idx', ''))
            msg = preload_camera_corrupt(
                results.get('images') or {}, seed_base, 'egocam',
                self.corruption, self.severity, self._FRAME_STRIDE)
            if _DEBUG:
                print(f'[corrupt] egocam {msg}', flush=True)
            return super().transform(results)
        results = super().transform(results)
        if (results is None or self.corruption in ('', None)
                or self.severity == 0):
            return results
        seed_base = (results.get('lidar_points', {}).get('lidar_path')
                     or results.get('lidar_path')
                     or results.get('sample_idx', ''))
        imgs, deltas = [], []
        # one random generator per camera view
        for v, img in enumerate(results['img']):
            rng = _rng(seed_base, 'egocam', v, self.corruption, self.severity)
            new = corrupt_image(img, self.corruption, self.severity, rng)
            if _DEBUG:
                deltas.append(float(np.mean(np.abs(
                    new.astype(np.float32) - img.astype(np.float32)))))
            imgs.append(new)
        results['img'] = imgs
        if _DEBUG:
            print(f'[corrupt] egocam {self.corruption} s{self.severity}: '
                  f'{len(imgs)} view(s), mean|dpixel|=' +
                  ','.join(f'{d:.1f}' for d in deltas), flush=True)
        return results


@TRANSFORMS.register_module()
class CorruptLoadCoopCameraDataOPV2V(LoadCoopCameraData):
    """LoadCoopCameraData that corrupts the camera images of every partner (one of CAMERA_CORRUPTIONS).

    Pixel corruptions are applied after the resize of the loader, with the motion-blur kernel scaled by the mean
    resize factor. spatial_misalign and temporal_misalign change the `images` dict of each partner before loading;
    every partner has its own random generator in every frame.
    """

    _FRAME_STRIDE = 2  # OPV2V file names advance by 2 from one 10 Hz frame to the next

    def __init__(self, corruption='', severity=0, **kwargs):
        super().__init__(**kwargs)
        _check(corruption, severity, CAMERA_CORRUPTIONS)
        self.corruption = corruption
        self.severity = int(severity)

    def transform(self, results):
        if (self.corruption in PRELOAD_CAMERA_CORRUPTIONS
                and self.severity > 0):
            for i, coop in enumerate(results.get('cooperators', [])):
                images = coop.get('images') or {}
                if not images:
                    continue
                msg = preload_camera_corrupt(
                    images, coop.get('lidar_path', i), 'coopcam',
                    self.corruption, self.severity, self._FRAME_STRIDE)
                if _DEBUG:
                    print(f'[corrupt] coopcam{i} {msg}', flush=True)
            return super().transform(results)
        results = super().transform(results)
        if self.corruption in ('', None) or self.severity == 0:
            return results
        cooperators = results.get('cooperators', [])
        # mean resize factor that the loader applied to the images
        blur_scale = float(np.mean(self.resize_lim))
        for i, entry in enumerate(results.get('coop_camera_data') or []):
            if not entry:
                continue
            agent_key = (cooperators[i].get('lidar_path', i)
                         if i < len(cooperators) else i)
            imgs, deltas = [], []
            for v, img in enumerate(entry['imgs']):
                rng = _rng(agent_key, 'coopcam', v, self.corruption,
                           self.severity)
                new = corrupt_image(img, self.corruption, self.severity, rng,
                                    blur_scale=blur_scale)
                if _DEBUG:
                    deltas.append(float(np.mean(np.abs(
                        new.astype(np.float32) - img.astype(np.float32)))))
                imgs.append(new)
            entry['imgs'] = imgs
            if _DEBUG:
                print(f'[corrupt] coopcam{i} {self.corruption} '
                      f's{self.severity}: {len(imgs)} view(s), '
                      'mean|dpixel|=' +
                      ','.join(f'{d:.1f}' for d in deltas), flush=True)
        return results


# ---------------------------------------------------------------------------
# Training augmentations
# ---------------------------------------------------------------------------
@TRANSFORMS.register_module()
class ModalityCorruptionAug(BaseTransform):
    """Training augmentation, placed after the loaders, that corrupts at most one modality of the ego per sample.

    With probability `clean_prob` the sample is left alone. Otherwise the point cloud (probability `lidar_prob`) or
    the images are corrupted, with name and severity drawn uniformly from `lidar_menu` / `camera_menu`, tuples of
    (name, severities). A corrupted cloud with fewer than `min_points` points is discarded and the sample stays
    clean. The draws differ from run to run (see `_worker_rng`)."""

    # menus of (corruption name, severities to draw from)
    DEFAULT_LIDAR_MENU = (
        ('beam_reduction', (1, 2, 3, 4, 5)),
        ('point_dropout', (1, 2, 3, 4, 5)),
        ('gaussian_noise', (1, 2, 3, 4, 5)),
    )
    DEFAULT_CAMERA_MENU = (
        ('brightness_dark', (1, 3, 5)),
        ('motion_blur', (1, 3, 5)),
        ('camera_missing', (1, 3, 5)),
    )

    def __init__(self,
                 clean_prob=0.4,
                 lidar_prob=0.7,
                 lidar_menu=None,
                 camera_menu=None,
                 min_points=64):
        self.clean_prob = float(clean_prob)
        self.lidar_prob = float(lidar_prob)
        self.min_points = int(min_points)
        self.lidar_menu = tuple(
            (str(n), tuple(int(s) for s in sev))
            for n, sev in (lidar_menu or self.DEFAULT_LIDAR_MENU))
        self.camera_menu = tuple(
            (str(n), tuple(int(s) for s in sev))
            for n, sev in (camera_menu or self.DEFAULT_CAMERA_MENU))
        for name, _ in self.lidar_menu:
            _check_opv2v(name, 1, LIDAR_CORRUPTIONS)
        for name, _ in self.camera_menu:
            _check(name, 1, CAMERA_CORRUPTIONS)
            if name in PRELOAD_CAMERA_CORRUPTIONS:
                raise ValueError(
                    f'{name!r} rewrites calib/paths BEFORE the image is read '
                    'and cannot run in this post-load transform; use the '
                    'Corrupt* loader wrappers for it')

    @staticmethod
    def _pick(menu, rng):
        """Draw a (name, severity) pair from a menu of (name, severities) entries."""
        name, severities = menu[int(rng.integers(len(menu)))]
        return name, int(severities[int(rng.integers(len(severities)))])

    def transform(self, results):
        rng = _worker_rng(self)
        if rng.random() < self.clean_prob:
            if _DEBUG:
                print('[modaug] clean', flush=True)
            return results

        want_lidar = rng.random() < self.lidar_prob
        pts = results.get('points')
        imgs = results.get('img')

        if want_lidar and pts is not None:
            name, sev = self._pick(self.lidar_menu, rng)
            arr = pts.tensor.numpy()
            new = corrupt_points_opv2v(arr, name, sev, rng)
            # too few points left: return the sample unchanged
            if len(new) < self.min_points:
                if _DEBUG:
                    print(f'[modaug] lidar {name} s{sev}: vetoed '
                          f'({len(new)} < {self.min_points} pts)', flush=True)
                return results
            results['points'] = pts.__class__(
                new, points_dim=new.shape[1],
                attribute_dims=pts.attribute_dims)
            results['num_pts_feats'] = new.shape[1]
            if _DEBUG:
                print(f'[modaug] lidar {name} s{sev}: {len(arr)} -> '
                      f'{len(new)} pts', flush=True)
            return results

        # camera side; also taken when the LiDAR side was drawn but the sample has no point cloud
        if imgs is not None:
            name, sev = self._pick(self.camera_menu, rng)
            out, deltas = [], []
            for img in imgs:
                new = corrupt_image(img, name, sev, rng)
                if _DEBUG:
                    deltas.append(float(np.mean(np.abs(
                        new.astype(np.float32) - img.astype(np.float32)))))
                out.append(new)
            results['img'] = out
            if _DEBUG:
                print(f'[modaug] camera {name} s{sev}: {len(out)} view(s), '
                      'mean|dpixel|=' +
                      ','.join(f'{d:.1f}' for d in deltas), flush=True)
        return results


@TRANSFORMS.register_module()
class TrainCorruptionAug(BaseTransform):
    """Training augmentation, placed after the loaders, that applies one fixed corruption per modality at random.

    With probability `lidar_prob` the ego point cloud gets corruption `lidar` at `lidar_severity`; independently,
    with probability `camera_prob` the ego images get `camera` at `camera_severity`. Partner data are not changed.
    A corrupted cloud with fewer than `min_points` points is discarded. `log_every` > 0 prints the number of
    corrupted samples every that many samples. The draws differ from run to run (see `_worker_rng`)."""

    def __init__(self,
                 lidar='',
                 lidar_severity=0,
                 lidar_prob=0.5,
                 camera='',
                 camera_severity=0,
                 camera_prob=0.5,
                 min_points=64,
                 log_every=0):
        self.lidar = str(lidar or '')
        self.lidar_severity = int(lidar_severity)
        self.lidar_prob = float(lidar_prob)
        self.camera = str(camera or '')
        self.camera_severity = int(camera_severity)
        self.camera_prob = float(camera_prob)
        self.min_points = int(min_points)
        self.log_every = int(log_every)
        if self.lidar:
            _check_opv2v(self.lidar, self.lidar_severity,
                         LIDAR_CORRUPTIONS)
        if self.camera:
            _check(self.camera, self.camera_severity, CAMERA_CORRUPTIONS)
            if self.camera in PRELOAD_CAMERA_CORRUPTIONS:
                raise ValueError(
                    f'{self.camera!r} rewrites calib/paths BEFORE the image '
                    'is read and cannot run in this post-load transform')
        if not self.lidar and not self.camera:
            raise ValueError('TrainCorruptionAug needs lidar= and/or camera=')
        # counters of the current process (every dataloader worker has its own)
        self._cnt_pid = None
        self._cnt = [0, 0, 0]  # samples seen, lidar fired, camera fired

    def _counters(self):
        """Counters [samples seen, lidar fired, camera fired] of the current process."""
        pid = os.getpid()
        if self._cnt_pid != pid:
            self._cnt_pid = pid
            self._cnt = [0, 0, 0]
        return self._cnt

    def transform(self, results):
        rng = _worker_rng(self)
        cnt = self._counters()
        cnt[0] += 1
        pts = results.get('points')
        imgs = results.get('img')

        if self.lidar and pts is not None and rng.random() < self.lidar_prob:
            arr = pts.tensor.numpy()
            new = corrupt_points_opv2v(arr, self.lidar, self.lidar_severity,
                                       rng)
            # the corrupted cloud replaces the loaded one only if enough points are left
            if len(new) >= self.min_points:
                results['points'] = pts.__class__(
                    new, points_dim=new.shape[1],
                    attribute_dims=pts.attribute_dims)
                results['num_pts_feats'] = new.shape[1]
                cnt[1] += 1
                if _DEBUG:
                    print(f'[trainaug] lidar {self.lidar} '
                          f's{self.lidar_severity}: {len(arr)} -> {len(new)} '
                          'pts', flush=True)
            elif _DEBUG:
                print(f'[trainaug] lidar {self.lidar} '
                      f's{self.lidar_severity}: vetoed ({len(new)} < '
                      f'{self.min_points} pts)', flush=True)

        if (self.camera and imgs is not None
                and rng.random() < self.camera_prob):
            out, deltas = [], []
            for img in imgs:
                new = corrupt_image(img, self.camera, self.camera_severity,
                                    rng)
                if _DEBUG:
                    deltas.append(float(np.mean(np.abs(
                        new.astype(np.float32) - img.astype(np.float32)))))
                out.append(new)
            results['img'] = out
            cnt[2] += 1
            if _DEBUG:
                print(f'[trainaug] camera {self.camera} '
                      f's{self.camera_severity}: {len(out)} view(s), '
                      'mean|dpixel|=' +
                      ','.join(f'{d:.1f}' for d in deltas), flush=True)

        if self.log_every > 0 and cnt[0] % self.log_every == 0:
            print(f'[trainaug pid={self._cnt_pid}] n={cnt[0]} '
                  f'lidar_fired={cnt[1]} ({cnt[1] / cnt[0]:.2f}) '
                  f'camera_fired={cnt[2]} ({cnt[2] / cnt[0]:.2f})',
                  flush=True)
        return results

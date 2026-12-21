# Copyright (c) 2026. Test-time sensor corruptions for robustness sweeps.
"""Sensor corruptions for the robustness experiments, each with severity levels 1 to 5.

LiDAR corruptions (`corrupt_points`), camera corruptions (`corrupt_image`, plus two that change the calibration or
the image path before loading) and loader wrappers that apply them in a test pipeline. Random draws are seeded per
sample (`_rng`). Corruption types and part of the parameters follow MultiCorrupt
(https://github.com/ika-rwth-aachen/multicorrupt, MIT license)."""

import os
import re
import zlib

import numpy as np

from mmdet3d.datasets.transforms import LoadPointsFromFile
from mmdet3d.registry import TRANSFORMS

try:  # optional: loaders of the separate CooperScene code base, wrapped at the end of this file
    from models.bevfusion.coop_transforms import (LoadCoopCameraData,
                                                  LoadCoopPointsFromFile)
    from models.bevfusion.loading import BEVLoadMultiViewImageFromFiles
    _HAS_COOPERSCENE = True
except ImportError:
    _HAS_COOPERSCENE = False

# set the environment variable CORRUPT_DEBUG=1 to print what is applied to each sample
_DEBUG = os.environ.get('CORRUPT_DEBUG', '0') == '1'

LIDAR_CORRUPTIONS = ('beam_reduction', 'point_dropout', 'gaussian_noise',
                     'fog_attenuation', 'snow')
# camera corruptions applied to the loaded image arrays
PIXEL_CAMERA_CORRUPTIONS = ('brightness_dark', 'motion_blur',
                            'camera_missing', 'dark')
# camera corruptions that change the calibration or the image path before the images are read
PRELOAD_CAMERA_CORRUPTIONS = ('spatial_misalign', 'temporal_misalign')
CAMERA_CORRUPTIONS = PIXEL_CAMERA_CORRUPTIONS + PRELOAD_CAMERA_CORRUPTIONS

# ---------------------------------------------------------------------------
# Parameters per severity level 1..5; the line above a table says what the corruption does
# ---------------------------------------------------------------------------
_N_BEAMS = 128  # elevation bins used as LiDAR beams (the CooperScene sensor has about 128 beams)
# beam_reduction: keep every k-th LiDAR beam (beam = bin of the elevation angle); severity sets k.
_BEAM_KEEP_EVERY = {1: 2, 2: 4, 3: 8, 4: 16, 5: 32}
# point_dropout: remove points uniformly at random; severity sets the removed fraction.
_DROP_RATIO = {1: 0.10, 2: 0.25, 3: 0.50, 4: 0.75, 5: 0.90}
# gaussian_noise: add Gaussian noise to x, y, z of every point; severity sets sigma in meters.
_NOISE_SIGMA_M = {1: 0.02, 2: 0.04, 3: 0.06, 4: 0.08, 5: 0.10}
# fog_attenuation: lose points and intensity with range; severity sets the extinction alpha in 1/m.
_FOG_ALPHA = {1: 0.005, 2: 0.010, 3: 0.015, 4: 0.030, 5: 0.060}

# brightness_dark: multiply the pixel values by a constant factor; severity sets the factor.
_DARK_FACTOR = {1: 0.60, 2: 0.45, 3: 0.30, 4: 0.20, 5: 0.10}
# motion_blur: blur along a line of random direction; severity sets the line length in pixels.
_BLUR_KSIZE = {1: 5, 2: 9, 3: 13, 4: 17, 5: 21}
# camera_missing: zero an image, decided at random per image; severity sets the probability.
_CAM_MISS_P = {1: 0.30, 2: 0.50, 3: 0.70, 4: 0.90, 5: 1.00}

# snow, dark, spatial_misalign: levels 1, 3, 5 correspond to the three levels of MultiCorrupt

# snow: flakes drop a point or pull it toward the sensor; severity sets the hit rate lambda in 1/m.
_SNOW_LAMBDA = {1: 5.79e-4, 2: 1.12e-3, 3: 2.17e-3, 4: 3.36e-3, 5: 5.21e-3}
_SNOW_SCATTER_P = 0.5   # share of hit points that are moved to the flake; the others are dropped
_SNOW_MIN_FLAKE_R = 1.0  # smallest distance of a flake return, in meters
_SNOW_FLAKE_I = 0.9     # intensity of a flake return, as a fraction of the largest in the cloud

# dark: gamma 2 and a brightness ceiling, plus shot and read noise; severity sets ceiling and noise.
_DARK_CEIL = {1: 0.60, 2: 0.50, 3: 0.40, 4: 0.35, 5: 0.30}  # on a 0..1 brightness scale
_DARK_GAMMA = 2.0
_DARK_POISSON = {1: 250.0, 2: 180.0, 3: 120.0, 4: 80.0, 5: 50.0}  # photon count at brightness 1
_DARK_GAUSS = {1: 0.008, 2: 0.013, 3: 0.018, 4: 0.022, 5: 0.026}  # read-noise sigma, 0..1 scale

# spatial_misalign: perturb the LiDAR-to-camera extrinsics; severity sets (probability, angle).
_SPATIAL_MIS = {1: (0.2, 1.0), 2: (0.3, 1.5), 3: (0.4, 2.0),
                4: (0.5, 2.5), 5: (0.6, 3.0)}  # (probability per frame, degrees about each axis)
_SPATIAL_TRANS_M = 2.0  # shift along the x axis of the LiDAR frame in meters, at every severity

# temporal_misalign: load the camera images of an earlier frame; severity sets the lag in frames.
_TEMPORAL_OFFSET = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}  # lag in frames (0.1 s per frame for 10 Hz data)


def _rng(*parts):
    """Random generator seeded with the crc32 of the key parts joined by '|': same key, same draws."""
    key = '|'.join(str(p) for p in parts)
    return np.random.default_rng(zlib.crc32(key.encode('utf-8')))


def _check(corruption, severity, allowed):
    """Raise ValueError for an unknown corruption name or a severity outside 1..5.

    An empty name or severity 0 (both mean "off") is accepted without any check."""
    if corruption in ('', None) or int(severity) == 0:
        return
    if corruption not in allowed:
        raise ValueError(
            f'corruption {corruption!r} not in {allowed}')
    if int(severity) not in (1, 2, 3, 4, 5):
        raise ValueError(f'severity must be in 1..5, got {severity}')


# ---------------------------------------------------------------------------
# LiDAR corruptions
# ---------------------------------------------------------------------------
def _ring_index(arr):
    """Beam index of every point, (P,) int64, inferred from the elevation angle; `arr` is (P, >=3), sensor frame.

    The elevation range found in this cloud is divided into `_N_BEAMS` uniform bins."""
    rho = np.hypot(arr[:, 0], arr[:, 1])
    elev = np.arctan2(arr[:, 2], np.maximum(rho, 1e-6))
    lo, hi = float(elev.min()), float(elev.max())
    width = max((hi - lo) / _N_BEAMS, 1e-9)
    return np.minimum(((elev - lo) / width).astype(np.int64), _N_BEAMS - 1)


def keep_rings(arr, ring, k, offset):
    """Keep the points whose beam index `ring` equals `offset` modulo `k`.

    If no point qualifies, the offset that keeps the most points is used, so the result is never empty."""
    mask = ring % k == offset
    if mask.any():
        return arr[mask]
    counts = np.bincount(ring % k, minlength=k)
    return arr[ring % k == int(counts.argmax())]


def snow_points(arr, severity, rng):
    """Simplified snowfall on a (P, >=3) cloud in the sensor frame; returns a new array.
    A point at range r is hit by a flake with probability 1 - exp(-lambda * r). A hit point is either dropped or
    moved along its ray to the distance of the flake, where it gets a high intensity."""
    lam = _SNOW_LAMBDA[int(severity)]
    arr = np.array(arr, dtype=np.float32, copy=True)
    r = np.linalg.norm(arr[:, :3], axis=1)
    hit = rng.random(len(arr)) < (1.0 - np.exp(-lam * r))
    scatter = hit & (rng.random(len(arr)) < _SNOW_SCATTER_P)
    drop = hit & ~scatter
    idx = np.nonzero(scatter)[0]
    if len(idx):
        # flake distance: exponential with rate lam truncated to [0, r] (inverse CDF), at least 1 m
        u = rng.random(len(idx))
        r_i = r[idx]
        d = -np.log1p(-u * (1.0 - np.exp(-lam * r_i))) / lam
        d = np.minimum(np.maximum(d, _SNOW_MIN_FLAKE_R), r_i)
        arr[idx, :3] *= (d / np.maximum(r_i, 1e-6))[:, None]
        if arr.shape[1] > 3:
            arr[idx, 3] = _SNOW_FLAKE_I * float(arr[:, 3].max())
    return arr[~drop]


def corrupt_points(arr, corruption, severity, rng):
    """Apply one LiDAR corruption to a (P, >=4) array of x, y, z, intensity in the frame of its own sensor.

    Returns a new array, or `arr` itself if the corruption is off or the cloud is empty."""
    severity = int(severity)
    if corruption in ('', None) or severity == 0 or len(arr) == 0:
        return arr
    arr = np.array(arr, dtype=np.float32, copy=True)

    if corruption == 'beam_reduction':
        k = _BEAM_KEEP_EVERY[severity]
        ring = _ring_index(arr)
        offset = int(rng.integers(k))  # first beam to keep, drawn per sample
        return keep_rings(arr, ring, k, offset)

    if corruption == 'point_dropout':
        p = _DROP_RATIO[severity]
        return arr[rng.random(len(arr)) >= p]

    if corruption == 'gaussian_noise':
        sigma = _NOISE_SIGMA_M[severity]
        arr[:, :3] += rng.normal(0.0, sigma, size=(len(arr), 3)).astype(
            np.float32)
        return arr

    if corruption == 'snow':
        return snow_points(arr, severity, rng)

    if corruption == 'fog_attenuation':
        # attenuation only: exp(-2 * alpha * r) is the survival probability and the intensity factor
        alpha = _FOG_ALPHA[severity]
        r = np.linalg.norm(arr[:, :3], axis=1)
        trans = np.exp(-2.0 * alpha * r)
        keep = rng.random(len(arr)) < trans
        arr = arr[keep]
        if arr.shape[1] > 3:
            arr[:, 3] *= trans[keep].astype(np.float32)
        return arr

    raise ValueError(f'unknown lidar corruption {corruption!r}')


# ---------------------------------------------------------------------------
# Camera corruptions on the loaded images
# ---------------------------------------------------------------------------
def corrupt_image(img, corruption, severity, rng, blur_scale=1.0):
    """Apply one pixel-level camera corruption to an (h, w, 3) uint8 or float32 image with values in 0..255.

    `blur_scale` multiplies the motion-blur kernel length, for images that were resized before this call."""
    severity = int(severity)
    if corruption in ('', None) or severity == 0:
        return img
    dtype = img.dtype
    out = img.astype(np.float32, copy=True)

    if corruption == 'brightness_dark':
        out = out * _DARK_FACTOR[severity]

    elif corruption == 'motion_blur':
        import cv2
        k = int(round(_BLUR_KSIZE[severity] * blur_scale))
        k = max(3, k | 1)  # odd, >= 3
        kernel = np.zeros((k, k), dtype=np.float32)
        angle = float(rng.uniform(0.0, 180.0))  # direction of the blur line in degrees
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        half = (k - 1) / 2.0
        for t in np.linspace(-half, half, 2 * k):
            x = int(round(half + t * c))
            y = int(round(half + t * s))
            kernel[y, x] = 1.0
        kernel /= kernel.sum()
        out = cv2.filter2D(out, -1, kernel)

    elif corruption == 'camera_missing':
        if rng.random() < _CAM_MISS_P[severity]:
            out[:] = 0.0

    elif corruption == 'dark':
        # on a 0..1 scale: stretch to full range, gamma and ceiling, then Poisson and Gaussian noise
        x = out / 255.0
        lo, hi = float(x.min()), float(x.max())
        x = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        x = (x ** _DARK_GAMMA) * _DARK_CEIL[severity]
        lam = _DARK_POISSON[severity]
        x = np.clip(rng.poisson(x * lam) / lam, 0.0, 1.0)
        x = np.clip(x + rng.normal(0.0, _DARK_GAUSS[severity], size=x.shape),
                    0.0, 1.0)
        out = (x * 255.0).astype(np.float32)

    else:
        raise ValueError(f'unknown camera corruption {corruption!r}')

    if np.issubdtype(dtype, np.integer):
        return np.clip(out, 0, 255).astype(dtype)
    return out.astype(dtype)


# ---------------------------------------------------------------------------
# Camera corruptions applied before the images are read
# ---------------------------------------------------------------------------
def spatial_misalign_matrix(severity, rng):
    """4x4 perturbation in the LiDAR frame, or None (no perturbation of this frame) with probability 1 - p.

    With (p, angle) = `_SPATIAL_MIS[severity]`: rotation by the angle about each of x, y, z, then 2 m along x."""
    p, deg = _SPATIAL_MIS[int(severity)]
    if rng.random() >= p:
        return None
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    rx = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    ry = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = rx @ ry @ rz
    T[0, 3] = _SPATIAL_TRANS_M
    return T


def apply_spatial_misalign(images_dict, severity, rng):
    """Right-multiply `lidar2cam` of every camera in `images_dict` by one perturbation matrix, in place.

    All cameras of the agent share the matrix. Returns True if this frame is perturbed."""
    T = spatial_misalign_matrix(severity, rng)
    if T is None:
        return False
    for cam in images_dict.values():
        arr = np.array(cam['lidar2cam'], dtype=np.float64)
        l2c = np.eye(4, dtype=np.float64)
        l2c[:arr.shape[0], :arr.shape[1]] = arr
        cam['lidar2cam'] = (l2c @ T).astype(np.float32)
    return True


# image file names end in <frame number>_camera<index>.<extension>
_FRAME_TOKEN_RE = re.compile(r'(\d+)(_camera\d+)(\.\w+)$')


def temporal_neighbor_path(img_path, offset_frames, frame_stride):
    """Path of the image `offset_frames` frames earlier; one frame is `frame_stride` in the file-name number.
    Smaller offsets are tried if that file does not exist. Returns `img_path` unchanged if no earlier file
    exists or if the name does not end in <frame number>_camera<index>.<extension>."""
    m = _FRAME_TOKEN_RE.search(img_path)
    if not m:
        return img_path
    num, width = int(m.group(1)), len(m.group(1))
    for k in range(int(offset_frames), 0, -1):
        tgt = num - k * frame_stride
        if tgt < 0:
            continue
        cand = (img_path[:m.start(1)] + str(tgt).zfill(width) + m.group(2)
                + m.group(3))
        if os.path.exists(cand):
            return cand
    return img_path


def apply_temporal_misalign(images_dict, severity, frame_stride):
    """Set `img_path` of every camera in `images_dict` to the image `severity` frames earlier, in place.

    The calibration is not changed. Returns the number of cameras whose path changed."""
    off = _TEMPORAL_OFFSET[int(severity)]
    changed = 0
    for cam in images_dict.values():
        new = temporal_neighbor_path(cam['img_path'], off, frame_stride)
        if new != cam['img_path']:
            cam['img_path'] = new
            changed += 1
    return changed


def preload_camera_corrupt(images_dict, seed_base, role, corruption,
                           severity, frame_stride):
    """Apply spatial_misalign or temporal_misalign to the `images` dict of one agent, in place.

    `seed_base` and `role` are parts of the random seed. Returns a message for the debug print."""
    if corruption == 'spatial_misalign':
        rng = _rng(seed_base, role, corruption, severity)
        hit = apply_spatial_misalign(images_dict, severity, rng)
        return ('spatial_misalign s%d %s' %
                (severity, 'applied' if hit else 'clean (gate)'))
    if corruption == 'temporal_misalign':
        n = apply_temporal_misalign(images_dict, severity, frame_stride)
        return f'temporal_misalign s{severity} rewired {n} cam(s)'
    raise ValueError(f'unknown pre-load corruption {corruption!r}')


# ---------------------------------------------------------------------------
# Loader wrappers
# ---------------------------------------------------------------------------
@TRANSFORMS.register_module()
class CorruptLoadPointsFromFile(LoadPointsFromFile):
    """LoadPointsFromFile that corrupts the ego point cloud after loading (128 beams for beam_reduction).

    Args:
        corruption (str): one of LIDAR_CORRUPTIONS; '' turns the corruption off.
        severity (int): 1 to 5; 0 turns the corruption off.
    """

    def __init__(self, corruption='', severity=0, **kwargs):
        super().__init__(**kwargs)
        _check(corruption, severity, LIDAR_CORRUPTIONS)
        self.corruption = corruption
        self.severity = int(severity)

    def transform(self, results):
        """Load the cloud and corrupt it; the random generator is seeded by the path of the LiDAR file."""
        results = super().transform(results)
        if self.corruption in ('', None) or self.severity == 0:
            return results
        pts = results['points']
        arr = pts.tensor.numpy()
        path = (results.get('lidar_points', {}).get('lidar_path')
                or results.get('lidar_path')
                or results.get('sample_idx', ''))
        rng = _rng(path, 'ego', self.corruption, self.severity)
        new = corrupt_points(arr, self.corruption, self.severity, rng)
        results['points'] = pts.__class__(
            new, points_dim=new.shape[1], attribute_dims=pts.attribute_dims)
        results['num_pts_feats'] = new.shape[1]
        if _DEBUG:
            print(f'[corrupt] ego {self.corruption} s{self.severity}: '
                  f'{len(arr)} -> {len(new)} pts '
                  f'({os.path.basename(str(results.get("lidar_path", "?")))})',
                  flush=True)
        return results


if _HAS_COOPERSCENE:

    @TRANSFORMS.register_module()
    class CorruptLoadCoopPointsFromFile(LoadCoopPointsFromFile):
        """LoadCoopPointsFromFile that corrupts the point cloud of every partner after loading.

        The corruptions assume the sensor at the origin: use `proj_first=False`, so that the partner clouds are
        still in their own sensor frames at this point. Same arguments as `CorruptLoadPointsFromFile`.
        """

        def __init__(self, corruption='', severity=0, **kwargs):
            super().__init__(**kwargs)
            _check(corruption, severity, LIDAR_CORRUPTIONS)
            self.corruption = corruption
            self.severity = int(severity)

        def transform(self, results):
            results = super().transform(results)
            if self.corruption in ('', None) or self.severity == 0:
                return results
            cooperators = results.get('cooperators', [])
            new_list = []
            for i, arr in enumerate(results.get('coop_points', [])):
                path = (cooperators[i].get('lidar_path', i)
                        if i < len(cooperators) else i)
                rng = _rng(path, 'coop', self.corruption, self.severity)
                new = corrupt_points(arr, self.corruption, self.severity, rng)
                if _DEBUG:
                    print(f'[corrupt] coop{i} {self.corruption} '
                          f's{self.severity}: {len(arr)} -> {len(new)} pts',
                          flush=True)
                new_list.append(new)
            results['coop_points'] = new_list
            return results

    @TRANSFORMS.register_module()
    class CorruptBEVLoadMultiViewImageFromFiles(BEVLoadMultiViewImageFromFiles
                                                ):
        """BEVLoadMultiViewImageFromFiles that corrupts the ego camera images (one of CAMERA_CORRUPTIONS).

        Pixel corruptions are applied to the loaded full-resolution images. spatial_misalign and
        temporal_misalign change `lidar2cam` / `img_path` in `results['images']` before the images are read.
        """

        _FRAME_STRIDE = 1  # step of the file-name frame number from one frame to the next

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
            imgs = []
            # one random generator per camera view
            for v, img in enumerate(results['img']):
                rng = _rng(seed_base, 'egocam', v, self.corruption,
                           self.severity)
                imgs.append(
                    corrupt_image(img, self.corruption, self.severity, rng))
            results['img'] = imgs
            if _DEBUG:
                print(f'[corrupt] egocam {self.corruption} '
                      f's{self.severity}: {len(imgs)} view(s)', flush=True)
            return results

    @TRANSFORMS.register_module()
    class CorruptLoadCoopCameraData(LoadCoopCameraData):
        """LoadCoopCameraData that corrupts the camera images of every partner (one of CAMERA_CORRUPTIONS).

        Pixel corruptions are applied after the resize and crop of the loader, with the motion-blur kernel scaled
        by the mean resize factor. spatial_misalign and temporal_misalign change the `images` dict of each partner
        before loading; every partner has its own random generator in every frame.
        """

        _FRAME_STRIDE = 1  # step of the file-name frame number from one frame to the next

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
                imgs = []
                for v, img in enumerate(entry['imgs']):
                    rng = _rng(agent_key, 'coopcam', v, self.corruption,
                               self.severity)
                    imgs.append(
                        corrupt_image(img, self.corruption, self.severity,
                                      rng, blur_scale=blur_scale))
                entry['imgs'] = imgs
                if _DEBUG:
                    print(f'[corrupt] coopcam{i} {self.corruption} '
                          f's{self.severity}: {len(imgs)} view(s)',
                          flush=True)
            return results

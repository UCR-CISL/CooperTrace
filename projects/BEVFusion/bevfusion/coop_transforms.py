"""Data pipeline transforms for cooperative (multi-agent) samples.

`LoadCoopPointsFromFile` and `LoadCoopCameraData` load the point clouds and camera images of the partners that
the cooperative dataset lists for a sample. `CoopPack3DDetInputs` packs the sample and puts the per-agent data,
the agent-to-ego transforms and the agent mask into the meta information, where the cooperative detectors read them.
"""

import copy

import mmcv
import numpy as np
import torch
from mmcv.transforms.base import BaseTransform
from mmengine.fileio import get
from PIL import Image

from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadCoopPointsFromFile(BaseTransform):
    """Load the point clouds of the partners in `results['cooperators']` into `results['coop_points']`.

    Files hold `load_dim` float32 values per point, of which the first `use_dim` are kept. With `proj_first` the
    clouds are moved into the ego frame with `results['transformation_matrix']` and cropped to `point_cloud_range`
    if that is given. Use `proj_first=False` with the LiDAR + camera detector, which transforms the clouds itself.
    """

    def __init__(self, load_dim=4, use_dim=4, coord_type='LIDAR',
                 proj_first=True, point_cloud_range=None):
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.coord_type = coord_type  # not read by this transform
        self.proj_first = proj_first
        self.point_cloud_range = point_cloud_range  # (x_min, y_min, z_min, x_max, y_max, z_max)

    def _load_points(self, pts_path):
        """Read a float32 file into a (P, use_dim) array; an unreadable file gives an empty (0, load_dim) array."""
        try:
            points = np.fromfile(pts_path, dtype=np.float32)
        except Exception:
            return np.zeros((0, self.load_dim), dtype=np.float32)

        valid_len = (points.size // self.load_dim) * self.load_dim
        points = points[:valid_len].reshape(-1, self.load_dim)
        points = points[:, :self.use_dim]
        return points

    def transform(self, results):
        """Add `results['coop_points']`: one (P, use_dim) float32 array per partner, in the order of the list.

        `results['transformation_matrix']` is (number of agent slots, 4, 4) agent-to-ego, with slot 0 the ego."""
        cooperators = results.get('cooperators', [])
        t_matrix = results.get('transformation_matrix', None)

        coop_points = []
        for i, coop in enumerate(cooperators):
            # The dataset class has already made lidar_path absolute.
            points = self._load_points(coop['lidar_path'])

            if self.proj_first and t_matrix is not None and len(points) > 0:
                T = t_matrix[i + 1]  # slot 0 is the ego, partner i is slot i + 1
                pts_3d = points[:, :3]
                ones = np.ones((pts_3d.shape[0], 1), dtype=np.float32)
                pts_homo = np.concatenate([pts_3d, ones], axis=1)  # (P, 4)
                pts_ego = (T @ pts_homo.T).T[:, :3]  # (P, 3), ego frame
                points[:, :3] = pts_ego

                if self.point_cloud_range is not None:
                    pr = self.point_cloud_range
                    mask = (
                        (points[:, 0] >= pr[0]) & (points[:, 0] <= pr[3]) &
                        (points[:, 1] >= pr[1]) & (points[:, 1] <= pr[4]) &
                        (points[:, 2] >= pr[2]) & (points[:, 2] <= pr[5]))
                    points = points[mask]

            coop_points.append(points)

        results['coop_points'] = coop_points
        return results


@TRANSFORMS.register_module()
class LoadCoopCameraData(BaseTransform):
    """Load the camera images and calibration matrices of every partner into `results['coop_camera_data']`.

    The list has one entry per partner: a dict (see `transform`), or None for a partner without images. With
    `apply_aug` every image is resized, cropped, flipped and rotated as in ImageAug3D; the options `final_dim`,
    `resize_lim`, `bot_pct_lim`, `rot_lim`, `rand_flip` and `is_train` have the same meaning as there.
    """

    def __init__(self, to_float32=True, color_type='color',
                 apply_aug=True, final_dim=(256, 512),
                 resize_lim=(0.64, 0.80), bot_pct_lim=(0.0, 0.0),
                 rot_lim=(-5.4, 5.4), rand_flip=True, is_train=True):
        self.to_float32 = to_float32
        self.color_type = color_type
        self.apply_aug = apply_aug
        self.final_dim = final_dim
        self.resize_lim = resize_lim
        self.bot_pct_lim = bot_pct_lim
        self.rot_lim = rot_lim
        self.rand_flip = rand_flip
        self.is_train = is_train

    def _compute_calibration(self, images_dict):
        """Build the calibration of one partner from its `images` dict (camera name -> info).

        Returns cam2img, lidar2cam, cam2lidar and lidar2img, each (V, 4, 4) for V cameras, and the image paths."""
        cam2img_list, lidar2cam_list = [], []
        cam2lidar_list, lidar2img_list = [], []
        img_paths = []

        for cam_name, cam_info in images_dict.items():
            img_paths.append(cam_info['img_path'])

            lidar2cam_array = np.array(
                cam_info['lidar2cam']).astype(np.float32)
            # Pad lidar2cam to 4x4 (a 3x4 matrix is accepted as well).
            lidar2cam_4x4 = np.eye(4, dtype=np.float32)
            lidar2cam_4x4[:lidar2cam_array.shape[0],
                          :lidar2cam_array.shape[1]] = lidar2cam_array
            lidar2cam_list.append(lidar2cam_4x4)

            # cam2lidar is the rigid inverse of lidar2cam: (R^T, -R^T t).
            lidar2cam_rot = lidar2cam_4x4[:3, :3]
            lidar2cam_trans = lidar2cam_4x4[:3, 3:4]
            camera2lidar = np.eye(4, dtype=np.float32)
            camera2lidar[:3, :3] = lidar2cam_rot.T
            camera2lidar[:3, 3:4] = -1 * np.matmul(
                lidar2cam_rot.T, lidar2cam_trans.reshape(3, 1))
            cam2lidar_list.append(camera2lidar)

            cam2img_array = np.eye(4, dtype=np.float32)
            cam2img_raw = np.array(
                cam_info['cam2img']).astype(np.float32)
            cam2img_array[:3, :3] = cam2img_raw[:3, :3]
            cam2img_list.append(cam2img_array)

            lidar2img_list.append(cam2img_array @ lidar2cam_4x4)

        return (np.stack(cam2img_list, axis=0),
                np.stack(lidar2cam_list, axis=0),
                np.stack(cam2lidar_list, axis=0),
                np.stack(lidar2img_list, axis=0),
                img_paths)

    def _sample_augmentation(self, H, W):
        """Draw the augmentation of one (H, W) image: random if `is_train`, otherwise the fixed center values.
        Returns the resize ratio, the resized (W, H), the crop box (left, top, right, bottom), the flip flag and
        the rotation in degrees."""
        fH, fW = self.final_dim
        if self.is_train:
            resize = np.random.uniform(*self.resize_lim)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int(
                (1 - np.random.uniform(*self.bot_pct_lim)) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.rand_flip and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.rot_lim)
        else:
            resize = np.mean(self.resize_lim)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.bot_pct_lim)) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def _img_transform(self, img, resize, resize_dims, crop, flip,
                       rotate):
        """Apply the sampled augmentation to one (H, W, 3) image.

        Returns the float32 image and the (4, 4) matrix that maps original to augmented pixel coordinates."""
        img = Image.fromarray(img.astype('uint8'), mode='RGB')
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)

        # Accumulate the 2D rotation and translation of resize, crop, flip and rotation.
        post_rot = np.eye(2) * resize
        post_tran = -np.array(crop[:2], dtype=np.float64)
        if flip:
            A = np.array([[-1, 0], [0, 1]], dtype=np.float64)
            b = np.array([crop[2] - crop[0], 0], dtype=np.float64)
            post_rot = A @ post_rot
            post_tran = A @ post_tran + b
        theta = rotate / 180 * np.pi
        A = np.array([[np.cos(theta), np.sin(theta)],
                       [-np.sin(theta), np.cos(theta)]])
        b = np.array([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A @ (-b) + b
        post_rot = A @ post_rot
        post_tran = A @ post_tran + b

        transform = np.eye(4, dtype=np.float32)
        transform[:2, :2] = post_rot.astype(np.float32)
        transform[:2, 3] = post_tran.astype(np.float32)

        return np.array(img).astype(np.float32), transform

    def transform(self, results):
        """Add `results['coop_camera_data']`. Each partner dict holds `imgs`, a list of V (H, W, 3) RGB arrays, and
        (V, 4, 4) calibration matrices in which LiDAR means the LiDAR frame of that partner."""
        cooperators = results.get('cooperators', [])
        coop_camera_data = []

        for coop in cooperators:
            images_dict = coop.get('images', {})
            if not images_dict:
                coop_camera_data.append(None)
                continue

            (cam2img, lidar2cam, cam2lidar, lidar2img,
             img_paths) = self._compute_calibration(images_dict)

            imgs = []
            for path in img_paths:
                img_bytes = get(path)
                img = mmcv.imfrombytes(
                    img_bytes, flag=self.color_type,
                    backend='pillow', channel_order='rgb')
                imgs.append(img)

            if not imgs:
                coop_camera_data.append(None)
                continue

            ori_shape = imgs[0].shape[:2]  # (H, W)

            # Every image draws its own augmentation parameters.
            img_aug_matrices = []
            if self.apply_aug:
                new_imgs = []
                for img in imgs:
                    H, W = img.shape[:2]
                    (resize, resize_dims, crop, flip,
                     rotate) = self._sample_augmentation(H, W)
                    new_img, aug_mat = self._img_transform(
                        img, resize, resize_dims, crop, flip, rotate)
                    new_imgs.append(new_img)
                    img_aug_matrices.append(aug_mat)
                imgs = new_imgs
            else:
                img_aug_matrices = [
                    np.eye(4, dtype=np.float32) for _ in imgs]

            if self.to_float32:
                imgs = [img.astype(np.float32) for img in imgs]

            coop_camera_data.append({
                'imgs': imgs,
                'cam2img': cam2img,
                'lidar2cam': lidar2cam,
                'cam2lidar': cam2lidar,
                'lidar2img': lidar2img,
                'img_aug_matrix': img_aug_matrices,
                'lidar_aug_matrix': np.eye(4, dtype=np.float32),  # partners get no 3D augmentation
                'img_shape': imgs[0].shape[:2],
                'ori_shape': ori_shape,
            })

        results['coop_camera_data'] = coop_camera_data
        return results


@TRANSFORMS.register_module()
class CoopPack3DDetInputs(BaseTransform):
    """Pack a cooperative sample: Pack3DDetInputs plus the multi-agent fields.

    `coop_points`, `transformation_matrix`, `coop_mask`, `coop_camera_data` and `coop_delay` are copied, when
    present, into the meta information of the data sample, where the cooperative detectors read them. `keys` and
    `meta_keys` are passed on to Pack3DDetInputs.
    """

    def __init__(self,
                 keys=('points', 'gt_bboxes_3d', 'gt_labels_3d'),
                 meta_keys=('box_type_3d', 'sample_idx', 'lidar_path',
                            'transformation_3d_flow', 'pcd_rotation',
                            'pcd_scale_factor', 'pcd_trans')):
        from mmdet3d.datasets.transforms.formating import Pack3DDetInputs
        self.keys = keys
        self.meta_keys = meta_keys
        self._packer = Pack3DDetInputs(
            keys=self.keys, meta_keys=self.meta_keys)

    def transform(self, results):
        """Pack `results` with Pack3DDetInputs and add the multi-agent fields to the metainfo of `data_samples`."""
        from mmdet3d.structures import BasePoints

        packed = self._packer.transform(results)

        # Per-agent lists go into metainfo; under 'inputs' pseudo_collate would regroup them.
        data_sample = packed['data_samples']
        # Delay of each agent slot in frames (0 for the ego), when the dataset provides it.
        if 'coop_delay' in results:
            data_sample.set_metainfo({'coop_delay': np.asarray(results['coop_delay'], dtype=np.int64)})

        if 'coop_points' in results:
            coop_points_tensors = []
            for pts in results['coop_points']:
                if isinstance(pts, np.ndarray):
                    coop_points_tensors.append(
                        torch.from_numpy(pts).float())
                elif isinstance(pts, BasePoints):
                    coop_points_tensors.append(pts.tensor.float())
                else:
                    coop_points_tensors.append(pts.float())

            # Pad with empty clouds to one entry per partner slot.
            if 'coop_mask' in results:
                n_coop_slots = len(results['coop_mask']) - 1  # slot 0 is the ego
                n_feats = (coop_points_tensors[0].shape[1]
                           if coop_points_tensors else 4)
                while len(coop_points_tensors) < n_coop_slots:
                    coop_points_tensors.append(
                        torch.zeros((0, n_feats), dtype=torch.float32))

            data_sample.set_metainfo({
                'coop_points': coop_points_tensors,
            })
        if 'transformation_matrix' in results:
            data_sample.set_metainfo({
                'transformation_matrix':
                    results['transformation_matrix'].astype(np.float32),
            })
        if 'coop_mask' in results:
            data_sample.set_metainfo({
                'coop_mask': results['coop_mask'],
            })
        if 'coop_camera_data' in results:
            data_sample.set_metainfo({
                'coop_camera_data': results['coop_camera_data'],
            })

        return packed

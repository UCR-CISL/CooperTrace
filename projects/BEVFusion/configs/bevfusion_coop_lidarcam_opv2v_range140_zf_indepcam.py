"""Cooperative LiDAR + camera detector on OPV2V whose camera branch needs no LiDAR at inference.

Inherits bevfusion_coop_lidarcam_opv2v_range140.py (frozen LiDAR detector, ego camera only, 10 epochs) and changes:
DepthSupLSSTransform on 384 x 800 images (LiDAR depth is only a training label), a model class that adds the depth
loss, LiDAR dropout on the ego cloud in training. `load_from`: merged checkpoint of the cooperative LiDAR detector
and the camera branch of a single-vehicle LiDAR + camera detector trained with the same view transform."""
_base_ = ['./bevfusion_coop_lidarcam_opv2v_range140.py']

custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion',
             'projects.BEVFusion.corruptions_opv2v',
             'projects.BEVFusion.coop_lidarcam_depthsup'],
    allow_failed_imports=False)

point_cloud_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
input_modality = dict(use_lidar=True, use_camera=True)
class_names = ['vehicle']
backend_args = None

# training augmentation of the ego cloud: keep 3 % of the points (severity 3) in 25 % of the samples
AUG_LIDAR = 'lidar_missing'
AUG_LIDAR_SEVERITY = 3
AUG_LIDAR_PROB = 0.25

IMG_DIM = [384, 800]  # network input size (height, width)

model = dict(
    type='CoopBEVFusionLidarCamDepthSup',
    view_transform=dict(
        _delete_=True,
        type='DepthSupLSSTransform',
        in_channels=256, out_channels=80,
        image_size=IMG_DIM, feature_size=[48, 100],
        xbound=[-140.8, 140.8, 0.4], ybound=[-40.0, 40.0, 0.4],
        zbound=[-10.0, 10.0, 20.0], dbound=[1.0, 60.0, 0.5],
        downsample=2, depth_loss_weight=3.0),
    # weights come from load_from, not from ImageNet
    img_backbone=dict(init_cfg=None))

# cooperative LiDAR detector merged with a trained camera branch
load_from = 'checkpoints/training_chain/opv2v/detector_coop_lidarcam_init.pth'

# Restated in full (lists do not merge through _base_): adds TrainCorruptionAug, 384 x 800 images.
train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color', backend_args=backend_args),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
    # partner clouds stay in their own frame; the detector moves them into the ego frame
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    # acts on the ego cloud only; partner clouds are not augmented
    dict(type='TrainCorruptionAug',
         lidar=AUG_LIDAR, lidar_severity=AUG_LIDAR_SEVERITY,
         lidar_prob=AUG_LIDAR_PROB,
         log_every=500),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True,
         with_attr_label=False),
    dict(type='ImageAug3D', final_dim=IMG_DIM, resize_lim=[0.96, 1.20],
         bot_pct_lim=[0.0, 0.0], rot_lim=[-5.4, 5.4], rand_flip=True,
         is_train=True),
    # no 3D augmentation: it would break the alignment between the ego and partner frames
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='GridMask', use_h=True, use_w=True, max_epoch=30, rotate=1,
         offset=False, ratio=0.5, mode=1, prob=0.0, fixed_prob=True),  # prob=0.0: never applied
    dict(type='PointShuffle'),
    dict(
        type='CoopPack3DDetInputs',
        keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_bboxes',
              'gt_labels'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow',
            'pcd_rotation', 'pcd_scale_factor', 'pcd_trans',
            'img_aug_matrix', 'lidar_aug_matrix', 'num_pts_feats',
            'coop_mask',
        ]),
]

# validation and test at the training image size: fixed resize by 1.08, crop 384 x 800
test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color', backend_args=backend_args),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    dict(type='ImageAug3D', final_dim=IMG_DIM, resize_lim=[1.08, 1.08],
         bot_pct_lim=[0.0, 0.0], rot_lim=[0.0, 0.0], rand_flip=False,
         is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='CoopPack3DDetInputs',
        keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'num_pts_feats',
            'coop_mask',
        ]),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

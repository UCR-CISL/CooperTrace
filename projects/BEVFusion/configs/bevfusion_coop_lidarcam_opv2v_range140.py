"""Cooperative LiDAR + camera detector (CoopBEVFusionLidarCam) on OPV2V: ego cameras added to the LiDAR detector.

Inherits the cooperative LiDAR config. All modules of the LiDAR detector are frozen; the image backbone, image neck,
view transform and a zero-initialized fuser are trained, so training starts exactly at the LiDAR detector.
Only the ego vehicle uses its cameras; partners contribute LiDAR. Validation uses every 4th sample of the test split.
`load_from`: cooperative LiDAR detector checkpoint."""
_base_ = ['./bevfusion_coop_lidar_opv2v_range140.py']

point_cloud_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
input_modality = dict(use_lidar=True, use_camera=True)
class_names = ['vehicle']
backend_args = None
data_root = 'data/opv2v/'

model = dict(
    type='CoopBEVFusionLidarCam',
    data_preprocessor=dict(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False),
    img_backbone=dict(
        type='mmdet.SwinTransformer',
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=[1, 2, 3],
        with_cp=True,  # gradient checkpointing for memory savings
        convert_weights=True,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=  # noqa: E251
            'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth'  # noqa: E501
        )),
    img_neck=dict(
        type='GeneralizedLSSFPN',
        in_channels=[192, 384, 768],
        out_channels=256,
        start_level=0,
        num_outs=3,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
        upsample_cfg=dict(mode='bilinear', align_corners=False)),
    view_transform=dict(
        type='DepthLSSTransform',
        in_channels=256,
        out_channels=80,
        image_size=[256, 512],
        feature_size=[32, 64],
        xbound=[-140.8, 140.8, 0.4],
        ybound=[-40.0, 40.0, 0.4],
        zbound=[-10.0, 10.0, 20.0],
        dbound=[1.0, 60.0, 0.5],
        downsample=2),
    fusion_layer=dict(
        type='ZeroInitFuser', in_channels=[80, 256], out_channels=256),
    # partner camera BEV warp, cell size 281.6 m / 352 = 0.8 m; unused with ego images only
    sttf=dict(discrete_ratio=0.8, downsample_rate=1),
)

# freeze every module of the LiDAR detector; the hook also keeps them in eval mode
custom_hooks = [
    dict(type='FreezeModulesHook',
         modules=['pts_voxel_encoder', 'pts_middle_encoder', 'pts_backbone',
                  'pts_neck', 'compress', 'expand', 'coop_fusion',
                  'bbox_head']),
]

train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color', backend_args=backend_args),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
    # partner clouds stay in their own frame; the detector moves them into the ego frame
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True,
         with_attr_label=False),
    dict(type='ImageAug3D', final_dim=[256, 512], resize_lim=[0.64, 0.80],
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

test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color', backend_args=backend_args),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    dict(type='ImageAug3D', final_dim=[256, 512], resize_lim=[0.72, 0.72],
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

_ds = dict(modality=input_modality, data_prefix=dict(pts='', img=''))

# every 4th sample of the test split (5986 samples)
_test_stride4 = list(range(0, 5986, 4))

train_dataloader = dict(dataset=dict(pipeline=train_pipeline, **_ds))
# validation after every epoch runs on this subset of the test split
val_dataloader = dict(dataset=dict(
    ann_file='opv2v_coop_infos_test.pkl', indices=_test_stride4,
    pipeline=test_pipeline, **_ds))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline, **_ds))

val_evaluator = dict(ann_file=data_root + 'opv2v_coop_infos_test.pkl')
test_evaluator = dict(ann_file=data_root + 'opv2v_coop_infos_test.pkl')

# cooperative LiDAR detector checkpoint
load_from = 'checkpoints/training_chain/opv2v/detector_coop_lidar.pth'

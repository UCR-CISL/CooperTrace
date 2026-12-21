"""OPV2V, stage 1 on the cooperative LiDAR + camera detector; intermediate base of the OPV2V LiDAR + camera configs.

Inherits the cooperative LiDAR stage-1 config and adds the camera branch to the frozen detector (CoopBEVFusionLidarCam,
DepthLSSTransform, 256 x 512 images) and the ego images to the pipelines. Only the ego vehicle uses its cameras.
Expects the LiDAR + camera detector checkpoint (`model.bevfusion_checkpoint`)."""
_base_ = ['./assoctrack_range140_q4_motr_coop_stage1.py']

point_cloud_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
class_names = ['vehicle']

model = dict(
    # camera branch added to the inherited detector, as in bevfusion_coop_lidarcam_opv2v_range140.py
    bevfusion=dict(
        type='CoopBEVFusionLidarCam',
        # partner camera BEV warp, cell size 281.6 m / 352 = 0.8 m; unused with ego images only
        sttf=dict(discrete_ratio=0.8, downsample_rate=1),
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
            # no gradient checkpointing: the backbone is frozen here
            with_cp=False,
            convert_weights=True,
            # no ImageNet initialization: the weights come from the detector checkpoint
            init_cfg=None),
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
        # normalization of partner images inside the detector; unused with ego images only
        data_preprocessor=dict(
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            bgr_to_rgb=False)),
    bevfusion_checkpoint=('checkpoints/detectors/bevfusion_coop_lidarcam_opv2v_range140/epoch_3.pth'),
    freeze_perception=True,
    # normalizes the ego images with the mean and std of the detector config
    data_preprocessor=dict(
        type='QueueDet3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False),
)

# Clip pipeline with the ego images; ImageAug3D uses fixed settings so that clips stay consistent.
train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color'),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4),
    # partner clouds stay in their own frame; the detector moves them into the ego frame
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True,
         with_attr_label=False),
    dict(type='ImageAug3D', final_dim=[256, 512], resize_lim=[0.72, 0.72],
         bot_pct_lim=[0.0, 0.0], rot_lim=[0.0, 0.0], rand_flip=False,
         is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='CoopPack3DDetInputs',
        keys=('points', 'img', 'gt_bboxes_3d', 'gt_labels_3d'),
        meta_keys=(
            'box_type_3d', 'sample_idx', 'lidar_path', 'img_path',
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'img_aug_matrix', 'num_pts_feats',
            'scenario', 'agent_id', 'timestamp', 'ego_pose',
            'gt_cur_centers', 'gt_cur_boxes', 'gt_vehicle_ids',
            'gt_past_traj', 'gt_fut_traj', 'gt_fut_traj_mask',
        ))
]

# test pipeline with the ego images; read by the evaluation tools, not used in training
test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True,
         color_type='color'),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=False),
    dict(type='ImageAug3D', final_dim=[256, 512], resize_lim=[0.72, 0.72],
         bot_pct_lim=[0.0, 0.0], rot_lim=[0.0, 0.0], rand_flip=False,
         is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='CoopPack3DDetInputs',
        keys=('points', 'img'),
        meta_keys=(
            'box_type_3d', 'sample_idx', 'lidar_path', 'img_path',
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'img_aug_matrix', 'num_pts_feats',
            'scenario', 'agent_id', 'timestamp', 'ego_pose',
        ))
]

train_dataloader = dict(
    dataset=dict(
        modality=dict(use_lidar=True, use_camera=True),
        data_prefix=dict(pts='', img=''),
        pipeline=train_pipeline))

max_epochs = 8
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=500,
         by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs,
         by_epoch=True, eta_min_ratio=0.05),
]

# checkpoint every epoch; max_keep_ckpts=-1 keeps all of them
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=-1))

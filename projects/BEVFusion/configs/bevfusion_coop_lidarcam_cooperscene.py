"""Cooperative LiDAR + camera detector (CoopBEVFusionLidarCam) on CooperScene, range +-72 m, up to 3 agents.
Base of bevfusion_coop_lidarcam_cooperscene_zf_indepcam.py, which replaces fuser, view transform and pipelines."""
_base_ = ['../../../configs/_base_/default_runtime.py']

custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion'], allow_failed_imports=False)

# ===================== Cooperative LiDAR+Camera Model =====================
# Per agent: LiDAR points (moved into the ego frame) -> sparse encoder -> LiDAR BEV (256 ch);
# camera -> Swin -> FPN -> depth LSS -> camera BEV (80 ch), warped into the ego frame for partners;
# fuser (256 ch) -> SECOND -> FPN (512 ch).
# Across agents: 1x1 conv (512 -> 256) -> SwapFusion -> 1x1 conv (256 -> 512) -> TransFusion head.

voxel_size = [0.1, 0.1, 0.2]
point_cloud_range = [-72.0, -72.0, -5.0, 72.0, 72.0, 3.0]
grid_size = [1440, 1440, 41]

class_names = ['vehicle']
num_classes = 1
input_modality = dict(use_lidar=True, use_camera=True)
backend_args = None

max_cav = 3

model = dict(
    type='CoopBEVFusionLidarCam',
    data_preprocessor=dict(
        type='CoopDet3DDataPreprocessor',
        pad_size_divisor=32,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        voxelize_cfg=dict(
            max_num_points=10,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=[120000, 160000],
            voxelize_reduce=True)),
    # Camera branch: Swin-T + GeneralizedLSSFPN + DepthLSS + ConvFuser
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
    # Images are 1920 x 1200 (one camera per agent): resized by about 0.30, cropped to 256 x 512.
    # Camera BEV grid: 144 m / 0.4 m = 360 cells, downsample 2 -> 180, as the LiDAR BEV (1440 / 8).
    view_transform=dict(
        type='DepthLSSTransform',
        in_channels=256,
        out_channels=80,
        image_size=[256, 512],
        feature_size=[32, 64],
        xbound=[-72.0, 72.0, 0.4],
        ybound=[-72.0, 72.0, 0.4],
        zbound=[-10.0, 10.0, 20.0],
        dbound=[1.0, 60.0, 0.5],
        downsample=2),
    fusion_layer=dict(
        type='ConvFuser', in_channels=[80, 256], out_channels=256),
    # LiDAR branch
    pts_voxel_encoder=dict(type='HardSimpleVFE', num_features=4),
    pts_middle_encoder=dict(
        type='BEVFusionSparseEncoder',
        in_channels=4,
        sparse_shape=grid_size,
        order=('conv', 'norm', 'act'),
        norm_cfg=dict(type='BN1d', eps=0.001, momentum=0.01),
        encoder_channels=((16, 16, 32), (32, 32, 64), (64, 64, 128),
                          (128, 128)),
        encoder_paddings=((0, 0, 1), (0, 0, 1), (0, 0, (1, 1, 0)), (0, 0)),
        block_type='basicblock'),
    pts_backbone=dict(
        type='SECOND',
        in_channels=256,
        out_channels=[128, 256],
        layer_nums=[5, 5],
        layer_strides=[1, 2],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        conv_cfg=dict(type='Conv2d', bias=False)),
    pts_neck=dict(
        type='SECONDFPN',
        in_channels=[128, 256],
        out_channels=[256, 256],
        upsample_strides=[1, 2],
        norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
        upsample_cfg=dict(type='deconv', bias=False),
        use_conv_for_no_stride=True),
    # Cooperative fusion components
    max_cav=max_cav,
    # BEV cell size for the partner camera warp: 144 m / 180 cells = 0.8 m
    sttf=dict(discrete_ratio=0.8, downsample_rate=1),
    fusion_channels=256,  # compress 512->256 before SwapFusion
    coop_fusion=dict(
        type='SwapFusionEncoder',
        channels=256,
        n_head=8,
        n_layers=3,
        window_size=9,
        agent_size=max_cav,
        mlp_dim=256,
        dim_head=32,
        dropout=0.1,
        use_mask=True),
    # Detection head
    bbox_head=dict(
        type='TransFusionHead',
        num_proposals=200,
        auxiliary=True,
        in_channels=512,
        hidden_channel=128,
        num_classes=num_classes,
        nms_kernel_size=3,
        bn_momentum=0.1,
        num_decoder_layers=1,
        decoder_layer=dict(
            type='TransformerDecoderLayer',
            self_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
            cross_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
            ffn_cfg=dict(
                embed_dims=128,
                feedforward_channels=256,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True),
            ),
            norm_cfg=dict(type='LN'),
            pos_encoding_cfg=dict(input_channel=2, num_pos_feats=128)),
        train_cfg=dict(
            dataset='OPV2V',
            point_cloud_range=point_cloud_range,
            grid_size=grid_size,
            voxel_size=voxel_size,
            out_size_factor=8,
            gaussian_overlap=0.1,
            min_radius=2,
            pos_weight=-1,
            code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            assigner=dict(
                type='HungarianAssigner3D',
                iou_calculator=dict(
                    type='BboxOverlaps3D', coordinate='lidar'),
                cls_cost=dict(
                    type='mmdet.FocalLossCost',
                    gamma=2.0,
                    alpha=0.25,
                    weight=0.15),
                reg_cost=dict(type='BBoxBEVL1Cost', weight=0.25),
                iou_cost=dict(type='IoU3DCost', weight=0.25))),
        test_cfg=dict(
            dataset='OPV2V',  # only 'nuScenes' and 'Waymo' select special handling in the head
            grid_size=grid_size,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            pc_range=point_cloud_range[:2],
            nms_type=None),
        common_heads=dict(
            center=[2, 2],
            height=[1, 2],
            dim=[3, 2],
            rot=[2, 2]),
        bbox_coder=dict(
            type='TransFusionBBoxCoder',
            pc_range=point_cloud_range[:2],
            post_center_range=[-82.0, -82.0, -8.0, 82.0, 82.0, 8.0],
            score_threshold=0.0,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            code_size=8),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            reduction='mean',
            loss_weight=1.0),
        loss_heatmap=dict(
            type='mmdet.GaussianFocalLoss',
            reduction='mean', loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25)))

# ===================== Dataset Settings =====================
dataset_type = 'CooperSceneCoopDataset'
data_root = 'data/cooperscene_benchmark/'

metainfo = dict(classes=class_names)
data_prefix = dict(pts='', img='')

# CooperScene: 1 front camera per agent, 1920x1200 RGB
# resize_lim=[0.27, 0.34] covers 518x324 to 653x408, crop to 256x512
train_pipeline = [
    # Ego camera images
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    # Ego LiDAR
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    # Partner LiDAR, kept in its own frame (the detector moves it into the ego frame)
    dict(
        type='LoadCoopPointsFromFile',
        load_dim=4,
        use_dim=4,
        proj_first=False),
    # Partner cameras
    dict(
        type='LoadCoopCameraData',
        to_float32=True,
        color_type='color',
        apply_aug=True,
        final_dim=[256, 512],
        resize_lim=[0.27, 0.34],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[-5.4, 5.4],
        rand_flip=True,
        is_train=True),
    dict(
        type='LoadAnnotations3D',
        with_bbox_3d=True,
        with_label_3d=True,
        with_attr_label=False),
    # Ego camera augmentation
    dict(
        type='ImageAug3D',
        final_dim=[256, 512],
        resize_lim=[0.27, 0.34],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[-5.4, 5.4],
        rand_flip=True,
        is_train=True),
    # No 3D augmentation (BEVFusionGlobalRotScaleTrans, BEVFusionRandomFlip3D):
    # it would break the alignment between the ego and partner frames.
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(
        type='GridMask',
        use_h=True,
        use_w=True,
        max_epoch=30,
        rotate=1,
        offset=False,
        ratio=0.5,
        mode=1,
        prob=0.0,
        fixed_prob=True),
    dict(type='PointShuffle'),
    dict(
        type='CoopPack3DDetInputs',
        keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d',
              'gt_bboxes', 'gt_labels'],
        meta_keys=[
            'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar',
            'ori_lidar2img', 'img_aug_matrix', 'box_type_3d', 'sample_idx',
            'lidar_path', 'img_path', 'transformation_3d_flow', 'pcd_rotation',
            'pcd_scale_factor', 'pcd_trans', 'img_aug_matrix',
            'lidar_aug_matrix', 'num_pts_feats',
            'coop_mask',
        ]),
]

test_pipeline = [
    dict(
        type='BEVLoadMultiViewImageFromFiles',
        to_float32=True,
        color_type='color',
        backend_args=backend_args),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=4,
        use_dim=4,
        backend_args=backend_args),
    dict(
        type='LoadCoopPointsFromFile',
        load_dim=4,
        use_dim=4,
        proj_first=False),
    dict(
        type='LoadCoopCameraData',
        to_float32=True,
        color_type='color',
        apply_aug=True,
        final_dim=[256, 512],
        resize_lim=[0.30, 0.30],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    dict(
        type='ImageAug3D',
        final_dim=[256, 512],
        resize_lim=[0.30, 0.30],
        bot_pct_lim=[0.0, 0.0],
        rot_lim=[0.0, 0.0],
        rand_flip=False,
        is_train=False),
    dict(
        type='PointsRangeFilter',
        point_cloud_range=point_cloud_range),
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

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='cooperscene_coop_infos_train.pkl',
        pipeline=train_pipeline,
        metainfo=metainfo,
        modality=input_modality,
        test_mode=False,
        data_prefix=data_prefix,
        box_type_3d='LiDAR',
        max_cav=max_cav,
        com_range=70.0,
        pcd_limit_range=[-72.0, -72.0, -5.0, 72.0, 72.0, 3.0],
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='cooperscene_coop_infos_val.pkl',
        pipeline=test_pipeline,
        metainfo=metainfo,
        modality=input_modality,
        data_prefix=data_prefix,
        test_mode=True,
        box_type_3d='LiDAR',
        max_cav=max_cav,
        com_range=70.0,
        pcd_limit_range=[-72.0, -72.0, -5.0, 72.0, 72.0, 3.0],
        backend_args=backend_args))

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='cooperscene_coop_infos_test.pkl',
        pipeline=test_pipeline,
        metainfo=metainfo,
        modality=input_modality,
        data_prefix=data_prefix,
        test_mode=True,
        box_type_3d='LiDAR',
        max_cav=max_cav,
        com_range=70.0,
        pcd_limit_range=[-72.0, -72.0, -5.0, 72.0, 72.0, 3.0],
        backend_args=backend_args))

# ===================== Evaluator Settings =====================
val_evaluator = dict(
    type='OPV2VMetric',
    ann_file=data_root + 'cooperscene_coop_infos_val.pkl',
    metric='bbox',
    iou_thresholds=[0.3, 0.5, 0.7],
    backend_args=backend_args)
test_evaluator = dict(
    type='OPV2VMetric',
    ann_file=data_root + 'cooperscene_coop_infos_test.pkl',
    metric='bbox',
    iou_thresholds=[0.3, 0.5, 0.7],
    backend_args=backend_args)

# ===================== Visualizer Settings =====================
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(
        type='WandbVisBackend',
        init_kwargs=dict(
            project='cooperscene-bevfusion',
            name='bevfusion_coop_lidarcam_cooperscene_agentfusion_pretrained',
        ),
    ),
]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer')

# ===================== Training Settings =====================
lr = 0.0001
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.33333333,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='CosineAnnealingLR',
        T_max=30,
        eta_min=lr * 1e-4,
        begin=0,
        end=30,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=10,
        eta_min=0.85 / 0.95,
        begin=0,
        end=10,
        by_epoch=True,
        convert_to_iter_based=True),
    dict(
        type='CosineAnnealingMomentum',
        T_max=20,
        eta_min=1,
        begin=10,
        end=30,
        by_epoch=True,
        convert_to_iter_based=True),
]

train_cfg = dict(by_epoch=True, max_epochs=30, val_interval=1)
val_cfg = dict()
test_cfg = dict()

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    # zero learning rate for the LiDAR encoder, reduced learning rate for the image backbone
    paramwise_cfg=dict(
        custom_keys={
            'pts_voxel_layer': dict(lr_mult=0, decay_mult=0),
            'pts_voxel_encoder': dict(lr_mult=0, decay_mult=0),
            'pts_middle_encoder': dict(lr_mult=0, decay_mult=0),
            'img_backbone': dict(lr_mult=0.1),
        }))

auto_scale_lr = dict(enable=False, base_batch_size=16)
log_processor = dict(window_size=50)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', interval=1))

# No checkpoint by default; set load_from in a child config or with --cfg-options.
load_from = None

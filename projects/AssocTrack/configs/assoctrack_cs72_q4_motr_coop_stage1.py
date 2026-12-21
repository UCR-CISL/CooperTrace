"""CooperScene, stage 1: tracker on the frozen cooperative LiDAR detector; base of the CooperScene stage configs.

Defines the detector (CoopBEVFusion, range +-72 m, BEV 180 x 180), the tracker (BEVFusionMOTRTrack), the clip dataset
(4 consecutive frames, up to 3 vehicles, roadside unit excluded) and the 8-epoch schedule. Only the tracker is
trained. Ground truth is kept inside `exam_pcd_limit_range`, which is not the detector range.
Expects the detector checkpoint (`model.bevfusion_checkpoint`) and the motion info file (`ann_file`)."""
_base_ = ['../../../configs/_base_/default_runtime.py']
custom_imports = dict(
    imports=[
        'projects.BEVFusion.bevfusion',
        'projects.UniAD.uniad',  # provides QueueDet3DDataPreprocessor
        'projects.AssocTrack.assoctrack',
    ],
    allow_failed_imports=False)

voxel_size = [0.1, 0.1, 0.2]
point_cloud_range = [-72.0, -72.0, -5.0, 72.0, 72.0, 3.0]
grid_size = [1440, 1440, 41]
# ground truth is kept inside this range (x: +-140.8 m, y: +-40 m), not inside the detector range
exam_pcd_limit_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
class_names = ['vehicle']
num_classes = 1
metainfo = dict(classes=class_names)
data_root = 'data/cooperscene/'
queue_length = 4  # frames per training clip
max_cav = 3  # maximum number of agents per sample, including the ego

# Frozen cooperative LiDAR detector. It voxelizes the points itself; batching is done by the
# tracker's QueueDet3DDataPreprocessor, not by the detector's own data preprocessor.
bevfusion_cfg = dict(
    type='CoopBEVFusion',
    max_cav=max_cav,
    fusion_channels=256,
    coop_fusion=dict(
        type='SwapFusionEncoder',
        agent_size=max_cav,
        channels=256,
        dim_head=32,
        dropout=0.1,
        mlp_dim=256,
        n_head=8,
        n_layers=3,
        use_mask=True,
        window_size=9),  # must divide the BEV side (180)
    data_preprocessor=dict(
        type='CoopDet3DDataPreprocessor',
        pad_size_divisor=32,
        voxelize_cfg=dict(
            max_num_points=10,
            point_cloud_range=point_cloud_range,
            voxel_size=voxel_size,
            max_voxels=[120000, 160000],
            voxelize_reduce=True)),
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
                iou_calculator=dict(type='BboxOverlaps3D', coordinate='lidar'),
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
            center=[2, 2], height=[1, 2], dim=[3, 2], rot=[2, 2]),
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
            type='mmdet.GaussianFocalLoss', reduction='mean', loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.L1Loss', reduction='mean', loss_weight=0.25)))

model = dict(
    type='BEVFusionMOTRTrack',
    bevfusion=bevfusion_cfg,
    # published CooperScene cooperative LiDAR detector checkpoint
    bevfusion_checkpoint=('checkpoints/cooperscene_benchmark/bevfusion_coop_lidar.pth'),
    freeze_perception=True,
    dim=128,
    dec_layers=3,
    dec_heads=4,
    det_score_thresh=0.15,  # stored by the model but not used by it
    birth_score_thresh=0.3,  # inference: existence probability at which a detection query starts a track
    track_keep_thresh=0.3,  # inference: existence probability at which a track is kept and outputs a box
    assoc_topk=120,  # maximum number of detection queries per frame
    gt_match_dist=2.0,  # m; maximum center distance for matching queries to ground truth
    max_miss=3,  # inference: consecutive frames a track is kept below the threshold
    use_qim=True,  # per-track query update (QIM) in the training rollout; predict() does not call it
    data_preprocessor=dict(
        type='QueueDet3DDataPreprocessor',
        pad_size_divisor=32))

# Clips of consecutive frames; no geometric augmentation, which would break the frame transforms.
train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4),
    # partner clouds are moved into the ego frame and cropped to the range by the loader
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=True, point_cloud_range=point_cloud_range),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True,
         with_attr_label=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(
        type='CoopPack3DDetInputs',
        keys=('points', 'gt_bboxes_3d', 'gt_labels_3d'),
        meta_keys=(
            'box_type_3d', 'sample_idx', 'lidar_path',
            'scenario', 'agent_id', 'timestamp', 'ego_pose',
            'gt_cur_centers', 'gt_cur_boxes', 'gt_vehicle_ids',
            'gt_past_traj', 'gt_fut_traj', 'gt_fut_traj_mask',
        ))
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=True, point_cloud_range=point_cloud_range),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='CoopPack3DDetInputs',
        keys=('points',),
        meta_keys=(
            'box_type_3d', 'sample_idx', 'lidar_path', 'num_pts_feats',
            'scenario', 'agent_id', 'timestamp', 'ego_pose',
        ))
]

train_dataloader = dict(
    batch_size=1,  # one clip per batch (the clip mode assumes batch size 1)
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CooperSceneMotionDataset',
        data_root=data_root,
        ann_file='cooperscene_motion_infos_train.pkl',
        pipeline=train_pipeline,
        metainfo=metainfo,
        modality=dict(use_lidar=True, use_camera=False),
        test_mode=False,
        data_prefix=dict(pts=''),
        box_type_3d='LiDAR',
        pcd_limit_range=exam_pcd_limit_range,  # range of the ground truth (see above)
        max_cav=max_cav,
        com_range=70.0,  # m; as in the detector training
        include_infra=False,  # the roadside unit (agent '0') is not used as a partner
        future_steps=50,  # steps per future trajectory in the info file (5 s at 10 Hz)
        past_steps=10,  # steps per past trajectory in the info file (1 s)
        queue_length=queue_length))

# no validation loop; evaluate offline with tools/eval_motion_pipeline.py
val_dataloader = None
val_evaluator = None
val_cfg = None
test_dataloader = None
test_evaluator = None
test_cfg = None

max_epochs = 8
train_cfg = dict(by_epoch=True, max_epochs=max_epochs)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, begin=0, end=500,
         by_epoch=False),
    dict(type='CosineAnnealingLR', T_max=max_epochs, begin=0, end=max_epochs,
         by_epoch=True, eta_min_ratio=0.05),
]

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=10, norm_type=2),
    # zero learning rate for the detector (also frozen by freeze_perception=True)
    paramwise_cfg=dict(
        custom_keys=dict(bevfusion=dict(lr_mult=0.0, decay_mult=0.0))))

# checkpoint every epoch; max_keep_ckpts=-1 keeps all of them
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=-1,
                    save_last=True))

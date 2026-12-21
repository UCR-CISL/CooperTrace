"""V2X-Seq, stage 1: tracker on the frozen cooperative LiDAR + camera detector, 10 epochs.

Inherits assoctrack_v2xseq_motr_stage1.py and adds the camera branch to the frozen detector (CoopBEVFusionLidarCam,
DepthSupLSSTransform, zero-initialized fuser) and the ego images to the pipelines (1920 x 1080 frames resized by
0.44, cropped to 384 x 800). Only the ego vehicle uses its cameras. Expects the detector checkpoint trained with
bevfusion_coop_lidarcam_v2xseq_zf_indepcam.py (`model.bevfusion_checkpoint`) and the inherited motion info file."""
_base_ = ['./assoctrack_v2xseq_motr_stage1.py']
point_cloud_range = [-100.8, -40.0, -3.5, 100.8, 40.0, 1.5]
class_names = ['vehicle']
_IMG_MEAN = [123.675, 116.28, 103.53]
_IMG_STD = [58.395, 57.12, 57.375]
model = dict(
    bevfusion=dict(
        type='CoopBEVFusionLidarCam',
        # partner camera BEV warp, cell size 201.6 m / 252 = 0.8 m; unused with ego images only
        sttf=dict(discrete_ratio=0.8, downsample_rate=1),
        img_backbone=dict(
            type='mmdet.SwinTransformer', embed_dims=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
            window_size=7, mlp_ratio=4, qkv_bias=True, qk_scale=None, drop_rate=0.0, attn_drop_rate=0.0,
            drop_path_rate=0.2, patch_norm=True, out_indices=[1, 2, 3], with_cp=False, convert_weights=True,
            init_cfg=None),  # weights come from the detector checkpoint
        img_neck=dict(
            type='GeneralizedLSSFPN', in_channels=[192, 384, 768], out_channels=256, start_level=0,
            num_outs=3, norm_cfg=dict(type='BN2d', requires_grad=True), act_cfg=dict(type='ReLU', inplace=True),
            upsample_cfg=dict(mode='bilinear', align_corners=False)),
        view_transform=dict(
            type='DepthSupLSSTransform', in_channels=256, out_channels=80,
            image_size=[384, 800], feature_size=[48, 100],
            xbound=[-100.8, 100.8, 0.4], ybound=[-40.0, 40.0, 0.4],
            zbound=[-10.0, 10.0, 20.0], dbound=[1.0, 60.0, 0.5],
            downsample=2, depth_loss_weight=3.0),
        fusion_layer=dict(type='ZeroInitFuser', in_channels=[80, 256], out_channels=256),
        data_preprocessor=dict(mean=_IMG_MEAN, std=_IMG_STD, bgr_to_rgb=False)),
    bevfusion_checkpoint='checkpoints/training_chain/v2xseq/detector_coop_lidarcam.pth',
    freeze_perception=True,
    data_preprocessor=dict(type='QueueDet3DDataPreprocessor', pad_size_divisor=32,
                           mean=_IMG_MEAN, std=_IMG_STD, bgr_to_rgb=False),
)
train_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True, color_type='color'),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    # partner clouds stay in their own frame; the detector moves them into the ego frame
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4, proj_first=False),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    # fixed settings (1920 x 1080 frames resized by 0.44, crop 384 x 800) so that clips stay consistent
    dict(type='ImageAug3D', final_dim=[384, 800], resize_lim=[0.44, 0.44], bot_pct_lim=[0.0, 0.0],
         rot_lim=[0.0, 0.0], rand_flip=False, is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='PointShuffle'),
    dict(type='CoopPack3DDetInputs',
         keys=('points', 'img', 'gt_bboxes_3d', 'gt_labels_3d'),
         meta_keys=('box_type_3d', 'sample_idx', 'lidar_path', 'img_path',
                    'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar', 'img_aug_matrix',
                    'num_pts_feats', 'scenario', 'agent_id', 'timestamp', 'ego_pose',
                    'gt_cur_centers', 'gt_cur_boxes', 'gt_vehicle_ids',
                    'gt_past_traj', 'gt_fut_traj', 'gt_fut_traj_mask')),
]
# test pipeline with the ego images; read by the evaluation tools, not used in training
test_pipeline = [
    dict(type='BEVLoadMultiViewImageFromFiles', to_float32=True, color_type='color'),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4, proj_first=False),
    dict(type='ImageAug3D', final_dim=[384, 800], resize_lim=[0.44, 0.44], bot_pct_lim=[0.0, 0.0],
         rot_lim=[0.0, 0.0], rand_flip=False, is_train=False),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='CoopPack3DDetInputs',
         keys=('points', 'img'),
         meta_keys=('box_type_3d', 'sample_idx', 'lidar_path', 'img_path',
                    'cam2img', 'ori_cam2img', 'lidar2cam', 'lidar2img', 'cam2lidar', 'img_aug_matrix',
                    'num_pts_feats', 'scenario', 'agent_id', 'timestamp', 'ego_pose')),
]
train_dataloader = dict(
    dataset=dict(modality=dict(use_lidar=True, use_camera=True),
                 data_prefix=dict(pts='', img=''),
                 pipeline=train_pipeline))

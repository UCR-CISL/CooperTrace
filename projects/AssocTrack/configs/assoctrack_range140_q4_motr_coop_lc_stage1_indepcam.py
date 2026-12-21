"""OPV2V, stage 1: tracker on the frozen cooperative LiDAR + camera detector, 8 epochs.

Inherits assoctrack_range140_q4_motr_coop_lc_stage1.py and matches the detector trained with
bevfusion_coop_lidarcam_opv2v_range140_zf_indepcam.py: DepthSupLSSTransform and 384 x 800 images. The detector is
built as CoopBEVFusionLidarCam (the class used to train it only adds a loss). Only the tracker is trained.
Expects the detector checkpoint (`model.bevfusion_checkpoint`) and the motion info file (`ann_file`, inherited)."""
_base_ = ['./assoctrack_range140_q4_motr_coop_lc_stage1.py']

point_cloud_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
class_names = ['vehicle']

model = dict(
    bevfusion=dict(
        # same view transform as the detector: depth-supervised LSS on 384 x 800 images
        view_transform=dict(
            _delete_=True,
            type='DepthSupLSSTransform',
            in_channels=256, out_channels=80,
            image_size=[384, 800], feature_size=[48, 100],
            xbound=[-140.8, 140.8, 0.4], ybound=[-40.0, 40.0, 0.4],
            zbound=[-10.0, 10.0, 20.0], dbound=[1.0, 60.0, 0.5],
            downsample=2, depth_loss_weight=3.0)),
    bevfusion_checkpoint='checkpoints/training_chain/opv2v/detector_coop_lidarcam.pth',
)

# Restated in full (lists do not merge through _base_); ImageAug3D: resize 1.08, crop 384 x 800.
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
    dict(type='ImageAug3D', final_dim=[384, 800], resize_lim=[1.08, 1.08],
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
    dict(type='ImageAug3D', final_dim=[384, 800], resize_lim=[1.08, 1.08],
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

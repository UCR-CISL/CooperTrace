"""Cooperative LiDAR detector (CoopBEVFusion) on OPV2V: up to 3 agents, fused by SwapFusion attention, 10 epochs.

Inherits the single-vehicle LiDAR detector config and adds the cross-agent fusion, the cooperative dataset and
pipelines (partner clouds are moved into the ego frame by the loader) and a fine-tuning schedule.
`load_from`: single-vehicle LiDAR detector checkpoint; the fusion module is not in it and keeps its initialization."""
_base_ = [
    './bevfusion_lidar_voxel01_second_secfpn_8xb4-cosine-30e_opv2v-3d_range140.py'  # noqa: E501
]

custom_imports = dict(
    imports=['projects.BEVFusion.bevfusion'], allow_failed_imports=False)

max_cav = 3  # maximum number of agents per sample, including the ego
point_cloud_range = [-140.8, -40.0, -5.0, 140.8, 40.0, 3.0]
class_names = ['vehicle']
backend_args = None

model = dict(
    type='CoopBEVFusion',
    data_preprocessor=dict(type='CoopDet3DDataPreprocessor'),
    max_cav=max_cav,
    fusion_channels=256,  # channels during the cross-agent fusion (the neck outputs 512)
    coop_fusion=dict(
        type='SwapFusionEncoder',
        channels=256,
        n_head=8,
        n_layers=3,
        window_size=4,  # must divide both BEV sides (352 and 100)
        agent_size=max_cav,
        mlp_dim=256,
        dim_head=32,
        dropout=0.1,
        use_mask=True),
)

dataset_type = 'OPV2VCoopDataset'
data_root = 'data/opv2v/'

train_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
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
        keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'],
        meta_keys=[
            'box_type_3d', 'sample_idx', 'lidar_path',
            'transformation_3d_flow', 'pcd_rotation', 'pcd_scale_factor',
            'pcd_trans', 'coop_mask',
        ]),
]

test_pipeline = [
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4,
         use_dim=4, backend_args=backend_args),
    dict(type='LoadCoopPointsFromFile', load_dim=4, use_dim=4,
         proj_first=True, point_cloud_range=point_cloud_range),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(
        type='CoopPack3DDetInputs',
        keys=['points'],
        meta_keys=[
            'box_type_3d', 'sample_idx', 'lidar_path', 'num_pts_feats',
            'coop_mask',
        ]),
]

_coop_ds = dict(
    type=dataset_type,
    max_cav=max_cav,
    com_range=70.0,  # m; partners farther from the ego are not used
    pcd_limit_range=point_cloud_range,
)

train_dataloader = dict(
    batch_size=2,
    dataset=dict(ann_file='opv2v_coop_infos_train.pkl',
                 pipeline=train_pipeline, **_coop_ds))
val_dataloader = dict(
    batch_size=2,
    dataset=dict(ann_file='opv2v_coop_infos_val.pkl',
                 pipeline=test_pipeline, **_coop_ds))
test_dataloader = dict(
    batch_size=1,
    dataset=dict(ann_file='opv2v_coop_infos_test.pkl',
                 pipeline=test_pipeline, **_coop_ds))

val_evaluator = dict(ann_file=data_root + 'opv2v_coop_infos_val.pkl')
test_evaluator = dict(ann_file=data_root + 'opv2v_coop_infos_test.pkl')

# single-vehicle LiDAR detector checkpoint (trained with the base config)
load_from = ('checkpoints/detectors/bevfusion_lidar_voxel01_second_secfpn_8xb4-cosine-30e_opv2v-3d_range140/epoch_30.pth')

# local visualization backend only (the base config also logs to Weights & Biases)
visualizer = dict(
    type='Det3DLocalVisualizer',
    vis_backends=[dict(type='LocalVisBackend')],
    name='visualizer')

# fine-tuning schedule: 10 epochs instead of the 30 of the base config
train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0002, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.33333333, by_epoch=False,
         begin=0, end=500),
    dict(type='CosineAnnealingLR', begin=0, T_max=10, end=10, by_epoch=True,
         eta_min_ratio=1e-4, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=0.85 / 0.95, begin=0,
         end=4, by_epoch=True, convert_to_iter_based=True),
    dict(type='CosineAnnealingMomentum', eta_min=1, begin=4, end=10,
         by_epoch=True, convert_to_iter_based=True),
]

# checkpoint every epoch; max_keep_ckpts=-1 keeps all of them
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=-1))

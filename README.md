# CooperTrace

**CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication**

Bo Wu, Dylan Wong, Jerry Li, Jiachen Li, Hang Qiu
University of California, Riverside

ICLR 2027

Paper (coming soon) | [Project page](https://cisl.ucr.edu/CooperTrace/) | [Model zoo](https://huggingface.co/cisl-hf/CooperTrace)

![Overview](docs/static/images/overview.png)

CooperTrace maps the LiDAR and camera streams of several connected vehicles to future
trajectories inside one differentiable graph. Each agent encodes its sensors into a BEV
feature, partner features are fused in the ego frame by cross-agent attention, detection
queries are propagated across frames as track queries, and the motion head forecasts
K = 6 trajectories over 5 s from the track query, the tracker-generated history, the fused
BEV and lane tokens.

## Results

Cooperative motion prediction under the unified protocol (Table 2 of the paper).

| Dataset | Method | minADE@5s (m) ↓ | minFDE@5s (m) ↓ | Coverage ↑ | EPA ↑ |
|---|---|---|---|---|---|
| OPV2V | CMP | 1.833 | 3.982 | 0.711 | 0.265 |
| OPV2V | UniV2X | 3.562 | 5.897 | 0.453 | −0.165 |
| OPV2V | **CooperTrace** | **1.374** | **3.261** | **0.893** | **0.441** |
| CooperScene | CMP | 0.757 | 1.424 | 0.219 | 0.185 |
| CooperScene | UniV2X | 2.656 | 4.695 | 0.143 | −0.050 |
| CooperScene | **CooperTrace** | 0.924 | 1.807 | **0.723** | **0.490** |
| V2X-Seq | CMP | 1.875 | 4.308 | 0.222 | 0.131 |
| V2X-Seq | UniV2X | 3.047 | 5.496 | 0.318 | −0.033 |
| V2X-Seq | **CooperTrace** | **1.019** | **1.873** | **0.803** | **0.480** |

minADE and minFDE are computed on the agents that each method covers. Coverage is the
fraction of eligible agents that receive a forecast, and EPA additionally penalizes false
tracks.

## Installation

The code is built on [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) v1.4.0 and its BEVFusion project.

**Docker**

```bash
docker build -f docker/Dockerfile -t coopertrace .
docker run --gpus all -it --shm-size 16g \
    -v /path/to/data:/workspace/CooperTrace/data \
    -v /path/to/checkpoints:/workspace/CooperTrace/checkpoints \
    coopertrace
```

**Manual** (Python 3.10, PyTorch 2.1.1, CUDA 12.1)

```bash
pip install -U openmim
mim install "mmengine==0.10.7" "mmcv==2.1.0" "mmdet==3.3.0"
pip install -c docker/constraints.txt spconv-cu120 einops easydict
pip install -c docker/constraints.txt -e .
python projects/BEVFusion/setup.py develop   # voxelization and BEV pooling ops
```

## Data

```
data/
├── opv2v/                                   # OPV2V: train/ validate/ test/ additional/
│   ├── opv2v_coop_motion_infos_cmp_{train,test}.pkl
│   └── map_labels_plain.pkl                 # lane polylines
├── cooperscene/                             # CooperScene: train/ validate/ test/ bin/
│   └── cooperscene_motion_infos_{train,val,test}.pkl
└── v2xseq/                                  # V2X-Seq-SPD, converted
    ├── bin/
    ├── v2xseq_motion_infos_{train,val}_full.pkl
    └── v2xseq_map_labels_all.pkl
```

The info files and lane labels of the test splits are in the model zoo under `eval_files/`.

## Model zoo

All checkpoints are on [Hugging Face](https://huggingface.co/cisl-hf/CooperTrace).

| Dataset | Config | Checkpoint | minADE@5s ↓ | minFDE@5s ↓ | Coverage ↑ | EPA ↑ |
|---|---|---|---|---|---|---|
| OPV2V | [coopertrace_opv2v.py](projects/AssocTrack/configs/coopertrace_opv2v.py) | [coopertrace_opv2v.pth](https://huggingface.co/cisl-hf/CooperTrace/blob/main/coopertrace_opv2v/coopertrace_opv2v.pth) | 1.374 | 3.261 | 0.893 | 0.441 |
| CooperScene | [coopertrace_cooperscene.py](projects/AssocTrack/configs/coopertrace_cooperscene.py) | [coopertrace_cooperscene.pth](https://huggingface.co/cisl-hf/CooperTrace/blob/main/coopertrace_cooperscene/coopertrace_cooperscene.pth) | 0.924 | 1.807 | 0.723 | 0.490 |
| V2X-Seq | [coopertrace_v2xseq.py](projects/AssocTrack/configs/coopertrace_v2xseq.py) | [coopertrace_v2xseq.pth](https://huggingface.co/cisl-hf/CooperTrace/blob/main/coopertrace_v2xseq/coopertrace_v2xseq.pth) | 1.019 | 1.873 | 0.803 | 0.480 |

```bash
huggingface-cli download cisl-hf/CooperTrace --include "coopertrace_*/*" --local-dir checkpoints
```

The model zoo also holds the intermediate models of each training stage (`training_chain/`), the
detectors, the ablation models and the retrained baselines. Its `TABLE_MAP.md` lists the checkpoint
behind every row of every table in the paper.

## Evaluation

```bash
bash tools/eval_coopertrace.sh opv2v          # or cooperscene, v2xseq
```

The script runs the model online over the test sequences and prints minADE / minFDE at 1, 3 and
5 s, coverage, EPA, MOTA and IDF1. It calls `tools/eval_motion_pipeline.py`, which also has the
switches for sensor corruption, communication delay and bandwidth limits (`--help`).

## Training

Training has four steps per dataset. Every step starts from the checkpoint of the previous one,
and all of them are in the model zoo under `training_chain/<dataset>/`.

| Step | Trains | OPV2V config |
|---|---|---|
| Detector | cooperative BEVFusion, LiDAR + camera | `projects/BEVFusion/configs/bevfusion_coop_lidarcam_opv2v_range140_zf_indepcam.py` |
| Stage 1 | tracker on the frozen detector | `projects/AssocTrack/configs/assoctrack_range140_q4_motr_coop_lc_stage1_indepcam.py` |
| Stage 2 | motion head on frozen perception | `projects/AssocTrack/configs/assoctrack_range140_q4_motr_coop_lc_stage2_map_indepcam.py` |
| Stage 3 | everything jointly | `projects/AssocTrack/configs/assoctrack_range140_q4_motr_coop_lc_stage3_map_reale2e.py` |

The CooperScene configs carry `cs72` in their names and the V2X-Seq configs `v2xseq`.

```bash
python tools/train.py <config>                      # one GPU
bash tools/dist_train.sh <config> <number of GPUs>  # several GPUs
```

Stage 2 reads position histories that the stage-1 tracker produced on the training split:

```bash
python tools/eval_motion_pipeline.py --cfg <stage-2 config> --ckpt <stage-1 checkpoint> \
    --test-pkl <training info file> --hist-source tracker --dump-hist-rich <history cache>
```

## Code overview

| Path | Content |
|---|---|
| `projects/BEVFusion/bevfusion/coop_bevfusion.py` | Cooperative detector. Per-agent BEV features are fused by cross-agent attention (`swap_fusion.py`) and the detection head runs on the fused BEV. In the released models partners contribute LiDAR and the camera branch uses the ego images. Also simulates the communication channel. |
| `projects/AssocTrack/assoctrack/motr_track.py` | The full model: detection queries, track queries carried across frames, and the call of the motion head on every live track. |
| `projects/AssocTrack/assoctrack/motion_model.py` | Motion head: K = 6 trajectories over 5 s from the track query, the tracker-generated history, the fused BEV and lane tokens. |
| `mmdet3d/datasets/opv2v_*.py`, `cooperscene_*.py` | Datasets at three levels: single vehicle, cooperative, and motion. V2X-Seq uses the OPV2V classes after conversion. |
| `tools/eval_motion_pipeline.py` | Evaluation under the unified protocol. |

## License

The code is released under the [MIT License](LICENSE). The files taken from MMDetection3D keep their
[Apache-2.0 License](MMDetection3D_LICENSE).

## Acknowledgement

This code builds on [MMDetection3D](https://github.com/open-mmlab/mmdetection3d),
[BEVFusion](https://github.com/mit-han-lab/bevfusion), [CoBEVT](https://github.com/DerrickXuNu/CoBEVT),
[OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) and [MOTR](https://github.com/megvii-research/MOTR).

## Citation

```bibtex
@inproceedings{wu2027coopertrace,
  title     = {CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication},
  author    = {Wu, Bo and Wong, Dylan and Li, Jerry and Li, Jiachen and Qiu, Hang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

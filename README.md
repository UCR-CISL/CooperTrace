# CooperTrace

**CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication**

Bo Wu, Dylan Wong, Jerry Li, Jiachen Li, Hang Qiu
University of California, Riverside

ICLR 2027

[**arXiv**](https://arxiv.org/abs/2612.37560) &nbsp;|&nbsp; [**Project Website**](https://cisl.ucr.edu/CooperTrace/) &nbsp;|&nbsp; [**Model Zoo**](https://huggingface.co/cisl-hf/CooperTrace) <picture><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FUCR-CISL%2FCooperTrace%2Fbadges%2Fdownloads.json" alt="downloads" align="absmiddle"></picture>

![Demo](assets/teaser.gif)

With the LiDAR reduced to 8 of its 64 beams, a single vehicle forecasts few of the vehicles around it. The camera (orange)
and V2X cooperation (green) each add more. With the original LiDAR, CooperTrace forecasts across 16 scenes of the OPV2V test set.

![Overview](docs/static/images/overview.png)

CooperTrace maps the LiDAR and camera streams of several connected vehicles to future
trajectories inside one differentiable graph. Each agent encodes its sensors into a BEV
feature, partner features are fused in the ego frame by cross-agent attention, detection
queries are propagated across frames as track queries, and the motion head forecasts
K = 6 trajectories over 5 s from the track query, the tracker-generated history, the fused
BEV and lane tokens.

## Results

Cooperative motion prediction under the unified protocol (Table 2 of the paper) on OPV2V, V2X-Seq and
[CooperScene](https://cisl.ucr.edu/CooperScene), our real-world cooperative driving dataset.

| Dataset | Method | minADE@5s (m) ↓ | minFDE@5s (m) ↓ | Coverage ↑ | EPA ↑ |
|---|---|---|---|---|---|
| OPV2V | CMP | 1.833 | 3.982 | 0.711 | 0.265 |
| OPV2V | UniV2X | 3.562 | 5.897 | 0.453 | −0.165 |
| OPV2V | **CooperTrace** | **1.374** | **3.261** | **0.893** | **0.441** |
| [CooperScene](https://cisl.ucr.edu/CooperScene) | CMP | 0.757 | 1.424 | 0.219 | 0.185 |
| [CooperScene](https://cisl.ucr.edu/CooperScene) | UniV2X | 2.656 | 4.695 | 0.143 | −0.050 |
| [CooperScene](https://cisl.ucr.edu/CooperScene) | **CooperTrace** | 0.924 | 1.807 | **0.723** | **0.490** |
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

The info files and lane labels of the test splits are in the model zoo. `python tools/download.py eval_files`
puts them in `checkpoints/eval_files/<dataset>/`, from where they go into `data/<dataset>/`.

CooperScene is available from its [project page](https://cisl.ucr.edu/CooperScene). Its benchmark code is at
[UCR-CISL/CooperScene](https://github.com/UCR-CISL/CooperScene).

## Model zoo

All checkpoints are on [Hugging Face](https://huggingface.co/cisl-hf/CooperTrace).

| Dataset | Config | Checkpoint (`tools/download.py`) | minADE@5s ↓ | minFDE@5s ↓ | Coverage ↑ | EPA ↑ |
|---|---|---|---|---|---|---|
| OPV2V | [coopertrace_opv2v.py](projects/CooperTrace/configs/coopertrace_opv2v.py) | `opv2v` (179 MB) | 1.374 | 3.261 | 0.893 | 0.441 |
| [CooperScene](https://cisl.ucr.edu/CooperScene) | [coopertrace_cooperscene.py](projects/CooperTrace/configs/coopertrace_cooperscene.py) | `cooperscene` (180 MB) | 0.924 | 1.807 | 0.723 | 0.490 |
| V2X-Seq | [coopertrace_v2xseq.py](projects/CooperTrace/configs/coopertrace_v2xseq.py) | `v2xseq` (179 MB) | 1.019 | 1.873 | 0.803 | 0.480 |

```bash
pip install -U huggingface_hub
python tools/download.py opv2v        # or cooperscene, v2xseq, a folder of the model zoo, or all
# -> checkpoints/coopertrace_opv2v/{coopertrace_opv2v.py, coopertrace_opv2v.pth}
```

The model zoo also holds the intermediate models of each training stage (`training_chain/`), the
detectors, the ablation models and the retrained baselines. Its `TABLE_MAP.md` lists the checkpoint
behind every row of every table in the paper. The CooperScene detectors are in the
[CooperScene model zoo](https://huggingface.co/cisl-hf/CooperScene).

## Evaluation

```bash
bash tools/eval_coopertrace.sh opv2v          # or cooperscene, v2xseq
```

The script runs the model online over the test sequences and prints minADE / minFDE at 1, 3 and
5 s, coverage, EPA, MOTA and IDF1. It calls `tools/eval_motion_pipeline.py`, which also has the
switches for sensor corruption, communication delay and bandwidth limits (`--help`).

The numbers of two runs can differ in the last digit, because the sparse convolutions are not bit-reproducible on
the GPU. Over our runs the differences stayed within 0.002 m in minFDE@5s and 0.001 in coverage and EPA.

## Training

Training has four steps per dataset. Every step starts from the checkpoint of the previous one,
and all of them are in the model zoo under `training_chain/<dataset>/`.

| Step | Trains | Config |
|---|---|---|
| Detector | cooperative BEVFusion, LiDAR + camera | `detector_coop_lidarcam.py` |
| Stage 1 | tracker on the frozen detector | `stage1_tracker.py` |
| Stage 2 | motion head on frozen perception | `stage2_motion.py` |
| Stage 3 | everything jointly | `stage3_joint.py` |

The configs are in `projects/CooperTrace/configs/<dataset>/`, with `<dataset>` one of `opv2v`, `cooperscene`, `v2xseq`.
The other files of these folders are the configs they inherit from.

```bash
python tools/train.py <config>                      # one GPU
bash tools/dist_train.sh <config> <number of GPUs>  # several GPUs
```

Stage 2 reads position histories that the stage-1 tracker produced on the training split:

```bash
python tools/eval_motion_pipeline.py --cfg <stage-2 config> --ckpt <stage-1 checkpoint> \
    --test-pkl <training info file> --hist-source tracker --dump-hist-rich <history cache>
```

## CooperScene

CooperTrace is developed together with [CooperScene](https://cisl.ucr.edu/CooperScene), a real-world, multi-agent, multi-modal
cooperative autonomy dataset with C-V2X communication characterization, recorded with three connected
vehicles and one roadside unit.
[Project page](https://cisl.ucr.edu/CooperScene) | [Code and benchmark](https://github.com/UCR-CISL/CooperScene) | [Model zoo](https://huggingface.co/cisl-hf/CooperScene)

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
  year      = {2027},
  eprint    = {2612.37560},
  archivePrefix = {arXiv}
}
```

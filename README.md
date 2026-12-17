# CooperTrace

**CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication**

Bo Wu, Dylan Wong, Jerry Li, Jiachen Li, Hang Qiu
University of California, Riverside

ICLR 2027

<!-- Links: fill in when available -->
[Paper (coming soon)]() | [Project page (coming soon)]() | [CooperScene dataset](https://cisl.ucr.edu/cooperscene)

![Overview](docs/static/images/overview.png)

CooperTrace maps the LiDAR and camera streams of several connected vehicles to future
trajectories inside one differentiable graph. Each agent encodes its sensors into a BEV
feature, partner features are fused in the ego frame by cross-agent attention, detection
queries are propagated across frames as track queries, and the motion head forecasts
K = 6 trajectories over 5 s from the track query, the tracker-generated history, the fused
BEV and lane tokens.

## Status

This repository is being prepared for release.

- [ ] Training and evaluation code
- [ ] Model checkpoints for OPV2V, CooperScene and V2X-Seq
- [ ] Dataset converters and evaluation files of the unified protocol
- [ ] Baseline re-evaluation (CMP, UniV2X)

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

## Citation

```bibtex
@inproceedings{wu2027coopertrace,
  title     = {CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication},
  author    = {Wu, Bo and Wong, Dylan and Li, Jerry and Li, Jiachen and Qiu, Hang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

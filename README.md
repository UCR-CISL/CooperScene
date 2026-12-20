# CooperScene: Multi-Modal Cooperative Autonomy Benchmark with C-V2X Communication Characterization

**🏆 ECCV 2026 (Spotlight)** &nbsp;|&nbsp; [**arXiv**](https://arxiv.org/abs/2606.31219) &nbsp;|&nbsp; [**Project Website**](https://cisl.ucr.edu/CooperScene) &nbsp;|&nbsp; [**Model Zoo 🤗**](https://huggingface.co/cisl-hf/CooperScene)

![Demo](assets/demo_v2.gif)

## News

- **2026-12** **CooperScene v2** released on [Hugging Face](https://huggingface.co/datasets/cisl-hf/CooperScene): 30 scenes at intersections, highway ramps, parking lots and local streets. The 14 intersection scenes of v1 were refined with new poses, labels and camera calibration. v1 is no longer maintained. The code reads both versions, see [Dataset versions](#dataset-versions).
- **2026-07** 🎉 Paper accepted at **ECCV 2026** — selected as **Spotlight**!
- **2026-07** Dataset publicly released on the [Data Portal](https://data.ucr.edu/datasets/cooperscene/)

## Overview

CooperScene is the first real-world, multi-agent, multi-modal cooperative autonomy
dataset with C-V2X communication characterization. It features three connected
autonomous vehicles (CAVs) and one instrumented infrastructure roadside unit (RSU),
all equipped with multi-modal sensors and commercial off-the-shelf C-V2X
communication radios, interacting across diverse real-world traffic scenarios:
a signalized intersection, a highway drive with ramps, a parking lot and a local street.

### Key highlights (v2)

- **30 scenes**, **15,901** frames at 10 Hz: 14 intersection scenes (infrastructure + 3 CAVs), 7 highway / ramp scenes (2 CAVs), 5 parking-lot and 4 local-street scenes (3 CAVs)
- **50K** LiDAR sweeps and **44K** camera images
- **516K** globally consistent 3D bounding boxes with full 3D orientation, one set per frame, in one ENU frame per location
- Real-world C-V2X communication traces per frame (throughput, jitter, packet loss) and the raw radio logs
- Centimeter-level localization via GNSS-RTK and a joint multi-agent LiDAR pose graph, with the raw GNSS / INS logs included
- PTP-synchronized clocks and hardware triggering across all agents and sensors

### What this repo provides

Code to train and evaluate cooperative 3D detection on CooperScene, for both dataset versions:

- **Detection baselines**: 6 cooperative detectors and 4 BEVFusion variants, each as a config and a pretrained checkpoint in the
  [Hugging Face model zoo](https://huggingface.co/cisl-hf/CooperScene). The checkpoints and numbers of the paper are for v1. The v2 benchmark is coming soon.
- **Training and evaluation pipeline**: every model shares the same data loader, coordinate conventions and BEV / 3D AP metric.
- **C-V2X network-aware evaluation**: any model can be evaluated under a C-V2X bandwidth limit (the shared features are sent at 1.6 Mbit/s,
  which delays the data of the other agents) as well as with unlimited bandwidth.
- **Data preparation**: dataset converters and a Docker image, from the downloaded release to a training-ready setup in two commands.

---

## Model Zoo — Cooperative 3D Detection

> The numbers of this section and of [Benchmark Result](#benchmark-result) are those of the paper, on **CooperScene v1** (scenes 1 - 14 with the labels of the first release).
> The v2 benchmark (all 30 scenes) is coming soon. Its tables and checkpoints will be added here.

All models are trained on the CooperScene **train** split and evaluated on the
**test** split in the all-agent setting (ego + 2 CAVs + RSU, `V+2V+I`), reported
as mAP at IoU 0.3 / 0.5 / 0.7 under both the real **C-V2X** network and the
idealized **Unlimited** network. The full sweep over agent settings is in
[Benchmark Result](#benchmark-result).

| Model | Venue | mAP (C-V2X) @0.3/0.5/0.7 | mAP (Unlimited) @0.3/0.5/0.7 | Config | Checkpoint (`tools/download.py`) |
|---|---|---|---|---|---|
| [V2VNet](https://arxiv.org/abs/2008.07519) | ECCV 2020 | 0.32 / 0.23 / 0.13 | 0.81 / 0.75 / 0.50 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/v2vnet/v2vnet.py) | `v2vnet` (177 MB) |
| [V2X-ViT](https://arxiv.org/abs/2203.10638) | ECCV 2022 | 0.60 / 0.52 / 0.33 | 0.80 / 0.74 / 0.50 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/v2xvit/v2xvit.py) | `v2xvit` (167 MB) |
| [CoBEVT](https://arxiv.org/abs/2207.02202) | CoRL 2022 | 0.59 / 0.50 / 0.32 | 0.82 / 0.75 / 0.54 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/cobevt/cobevt.py) | `cobevt` (138 MB) |
| [V2VAM](https://arxiv.org/abs/2212.08273) | T-IV 2023 | 0.62 / 0.54 / 0.34 | 0.84 / 0.78 / 0.53 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/v2vam/v2vam.py) | `v2vam` (116 MB) |
| [ERMVP](https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_ERMVP_Communication-Efficient_and_Collaboration-Robust_Multi-Vehicle_Perception_in_Challenging_Environments_CVPR_2024_paper.html) | CVPR 2024 | 0.64 / 0.56 / 0.36 | 0.87 / 0.81 / 0.57 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/ermvp/ermvp.py) | `ermvp` (138 MB) |
| [CoSDH](https://arxiv.org/abs/2503.03430) | CVPR 2025 | 0.75 / 0.61 / 0.41 | 0.81 / 0.73 / 0.52 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/cosdh/cosdh.py) | `cosdh` (111 MB) |

**BEVFusion** ([ICRA 2023](https://arxiv.org/abs/2205.13542)), single-agent and
cooperative, LiDAR-only and LiDAR+camera (BEV / 3D mAP @0.3/0.5/0.7;
cooperative rows use the `V+2V` setting):

| Agents | Modality | BEV mAP @0.3/0.5/0.7 | 3D mAP @0.3/0.5/0.7 | Config | Checkpoint (`tools/download.py`) |
|---|---|---|---|---|---|
| Single | LiDAR | 0.78 / 0.56 / 0.31 | 0.70 / 0.38 / 0.21 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/bevfusion/bevfusion_single_lidar.py) | `bevfusion_single_lidar` (115 MB) |
| Single | LiDAR+Cam | 0.80 / 0.57 / 0.33 | 0.72 / 0.42 / 0.23 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/bevfusion/bevfusion_single_lidarcam.py) | `bevfusion_single_lidarcam` (483 MB) |
| Coop | LiDAR | 0.90 / 0.84 / 0.56 | 0.87 / 0.73 / 0.30 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/bevfusion/bevfusion_coop_lidar.py) | `bevfusion_coop_lidar` (139 MB) |
| Coop | LiDAR+Cam | 0.90 / 0.83 / 0.61 | 0.87 / 0.74 / 0.35 | [config](https://huggingface.co/cisl-hf/CooperScene/blob/main/bevfusion/bevfusion_coop_lidarcam.py) | `bevfusion_coop_lidarcam` (519 MB) |

Reproduce any row in two commands (see [Quick Start](#quick-start) for the
Docker image and data preparation):

```bash
python tools/download.py ermvp
python tools/test.py assets/ermvp/ermvp.py assets/ermvp/ermvp.pth
```

---

## Data Download & Preparation

### Dataset versions

| | v1 (2026-07) | v2 (2026-12) |
|---|---|---|
| scenes | 14 (intersection) | 30 (intersection, highway, ramps, parking lot, local street) |
| extra files | `metadata.json` | `metadata.json`, `labels_global/`, `calibration.json`, `enu_origin.json`, raw GNSS / INS and C-V2X logs |
| poses, labels of scenes 1 - 14 | first release | re-estimated poses, re-annotated and reviewed labels |

**The code of this repository reads both.**
v1 stays available for reproducing the numbers of the paper but is no longer maintained. New work should use v2.
Results on scenes 1 - 14 are **not** comparable between v1 and v2 (different poses and labels).

### Download

<https://huggingface.co/datasets/cisl-hf/CooperScene>

```bash
pip install -U huggingface_hub
hf download cisl-hf/CooperScene --repo-type dataset --local-dir $DATA_DIR \
    --include "train/*" "validate/*" "test/*" "splits.json"
cd $DATA_DIR
for f in train/*.zip validate/*.zip test/*.zip; do unzip -q "$f"; done
```

Mini set (2.5 GB: 180 frames from nine scenes of all scene types, same layout), for a quick test of the pipeline:

```bash
hf download cisl-hf/CooperScene mini.zip --repo-type dataset --local-dir $DATA_DIR
cd $DATA_DIR && unzip -q mini.zip
```

`DATA_FORMAT.md` of the dataset describes every file and every field. After unpacking:

```
$DATA_DIR/
├── 1/ ... 30/                    scene id
│   ├── 0/  1/  2/  3/            agent id (0 = infrastructure, 1 - 3 = CAVs)
│   │   ├── <frame>.pcd           LiDAR point cloud
│   │   ├── <frame>_camera0.png   camera image
│   │   ├── <frame>.yaml          pose and labels (OPV2V format)
│   │   └── metadata.json         time stamps, GNSS / INS, C-V2X measurements
│   ├── labels_global/            all labels of every frame
│   ├── calibration.json          camera calibration
│   └── enu_origin.json           origin of the ENU frame
└── splits.json                   official train / val / test split
```

All poses and boxes are in **ENU** (one origin per location), in the OPV2V convention: `lidar_pose` and `vehicles.<id>.location / angle`
are global. A box is brought into the LiDAR frame of an agent with the inverse of that agent's `lidar_pose`.
Scenes 15 - 21 have two vehicles and scenes 15 - 30 no infrastructure unit, so the number of agents of a sample varies between 2 and 4.

<details><summary>v1 layout</summary>

```
cooperscene/                          v1
├── train/ validate/ test/
│   └── <scene>/<agent>/<tick>.{pcd,yaml}, <tick>_camera0.png, metadata.json
└── mcap/<scene>.mcap
```
</details>

### Data preparation

All models run on the mmengine pipeline and need `.pkl` index files plus `.bin`
point clouds. Run the converter **once** with `--convert-pcd` and drop the flag on later runs.
`--data-root` is the dataset folder (v2: contains `splits.json`, v1: contains `train/`, `validate/`, `test/`).
`--out-dir` (default: the data root) receives the index files, `--bin-dir` (default: next to every `.pcd`) the point clouds.

```bash
python tools/dataset_converters/coop_data_converter.py \
    --data-root /path/to/cooperscene \
    --convert-pcd
# -> <out-dir>/cooperscene_coop_infos_{train,val,test}.pkl
```
**Single-agent BEVFusion**:
```bash
python tools/dataset_converters/data_converter.py \
    --data-root /path/to/cooperscene \
    --out-dir   /path/to/cooperscene \
    --convert-pcd
# -> <out-dir>/cooperscene_infos_{train,val,test}.pkl
```
---
## Quick Start

### Docker

The image builds on `pytorch/pytorch:2.1.1-cuda12.1-cudnn8-devel` and installs
the full stack (mmengine / mmcv 2.1 / mmdet 3.x / mmdet3d 1.4 / spconv /
shapely). 

#### 1. Build the image

```bash
cd CooperScene/
docker build -t cooperscene -f docker/Dockerfile .
```

#### 2. Get configs + checkpoints from Hugging Face

```bash
cd CooperScene/
pip install -U huggingface_hub
python tools/download.py ermvp     # one model (any name from the Model Zoo tables)
python tools/download.py all       # or the whole model zoo
# -> assets/<model>/{<model>.py, <model>.pth}  (config + checkpoint together)
```

#### 3. Enter the container (bind code + dataset)

All configs use `data_root = 'data/cooperscene'`, so bind your dataset to
`…/data/cooperscene` and the commands below need no path overrides.

```bash
cd CooperScene/
docker run --gpus all -it --rm \
    -v "$(pwd)":/workspace/CooperScene \
    -v /path/to/cooperscene_dataset:/workspace/CooperScene/data/cooperscene \
    cooperscene bash
```

#### 4. Train (inside the container)
`tools/train.py` trains models on **train** split, and validates on **validate** split
```bash
python tools/train.py assets/ermvp/ermvp.py
```

Available configs (swap the path above for any of these):

- **BEVFusion** (single / cooperative × lidar / lidar-cam):
  `assets/bevfusion/bevfusion_single_lidar.py`, `assets/bevfusion/bevfusion_single_lidarcam.py`,
  `assets/bevfusion/bevfusion_coop_lidar.py`, `assets/bevfusion/bevfusion_coop_lidarcam.py`
- **CoBEVT / CoSDH / ERMVP / V2VAM / V2VNet / V2X-ViT**:
  `assets/cobevt/cobevt.py`, `assets/cosdh/cosdh.py`, `assets/ermvp/ermvp.py`,
  `assets/v2vam/v2vam.py`, `assets/v2vnet/v2vnet.py`, `assets/v2xvit/v2xvit.py`

#### 5. Evaluate

`tools/test.py` evaluates the **test** split by default. Each config has a
matching checkpoint in the same folder (`<model>.pth`):

```bash
# ERMVP
python tools/test.py assets/ermvp/ermvp.py assets/ermvp/ermvp.pth

# BEVFusion (cooperative lidar)
python tools/test.py assets/bevfusion/bevfusion_coop_lidar.py \
                     assets/bevfusion/bevfusion_coop_lidar.pth
```

#### Table 2: agent settings x network

The cooperative `CoopDataset` accepts two eval-time knobs (override with
`--cfg-options test_dataloader.dataset.<field>=...`):

| Field | Values | Meaning |
|---|---|---|
| `agent_setting` | `V+I`, `V+V`, `V+V+I`, `V+2V`, `V+2V+I`, `None` | which cooperators participate; sub-settings are averaged over every valid agent combination. `None` = full V+2V+I, no expansion |
| `network` | `unlimited`, `cv2x` | `unlimited` = perfect sharing (mAP Unlimited); `cv2x` = async transmission delay from `share_size_mb` (per cooperator, Table 2) and `cv2x_throughput` (default 1.6 Mbps), giving mAP (C-V2X) |

Single setting example (V+V over C-V2X for v2vnet):

```bash
python tools/test.py assets/v2vnet/v2vnet.py assets/v2vnet/v2vnet.pth \
    --cfg-options \
        test_dataloader.dataset.agent_setting=V+V \
        test_dataloader.dataset.network=cv2x \
        test_dataloader.dataset.share_size_mb=10.0
```

Full Table 2 sweep (all models x settings x networks):

```bash
bash tools/run_table2.sh                 # -> work_dirs/table2/<model>__<setting>__<network>/
MODELS="cobevt" SETTINGS="V+I V+2V+I" NETWORKS=cv2x bash tools/run_table2.sh
```


### Local install

Tested with Python 3.10 / CUDA 12.1 / PyTorch 2.1. Dependencies are listed in
`requirements.txt` (use `mim` so the correct `mmcv` wheel is fetched):

```bash
cd CooperScene/
pip install -U openmim
mim install -r requirements.txt
# BEVFusion configs need the CUDA ops, built once from the repo root:
python models/bevfusion/setup.py develop
```

---

## Arguments


Common parameters you'll override most often:

| Field | Meaning |
|---|---|
| `train_dataloader.batch_size` | per-GPU batch (default 4) |
| `train_dataloader.num_workers` | worker processes (default 4) |
| `*_dataloader.dataset.data_root` | dataset root (v2: the folder with `splits.json`, v1: the folder with `train/`, `validate/`, `test/`, default `data/cooperscene`) |
| `*_dataloader.dataset.ann_file` | `.pkl` index for that split (e.g. `cooperscene_coop_infos_val.pkl`) |
| `optim_wrapper.optimizer.lr` | base learning rate (per-config) |
| `train_cfg.max_epochs` | total epochs (per-config) |
| `load_from` | warm-start checkpoint path (default `None` = train from scratch) |

Override any of these from the CLI with `--cfg-options`. Example (ermvp):

```bash
python tools/train.py assets/ermvp/ermvp.py \
    --cfg-options \
        train_dataloader.batch_size=2 \
        train_dataloader.num_workers=8 \
        train_dataloader.dataset.data_root=/path/to/cooperscene \
        train_cfg.max_epochs=30 \
        optim_wrapper.optimizer.lr=5e-4 \
        load_from=/path/to/ckpt.pth
```

---

## Benchmark Result

Full details in the [paper](https://arxiv.org/abs/2606.31219) and on the
[project website](https://cisl.ucr.edu/CooperScene#benchmark).

### Cooperative 3D Object Detection

Benchmark of cooperative perception under C-V2X and unlimited (infeasible)
network, with increasing number of agents, in terms of accuracy (mAP), total
data sharing size per frame, and the latency if all data were to be transmitted
over C-V2X. **Bold** marks the best result per column within each method.

| Model | Agents | C-V2X @0.3 | C-V2X @0.5 | C-V2X @0.7 | Unlim. @0.3 | Unlim. @0.5 | Unlim. @0.7 | Sharing Size (MB) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| V2VNet | V+I | **0.43** | **0.33** | **0.20** | 0.55 | 0.42 | 0.23 | 10.0 | 64,349 |
| V2VNet | V+V | 0.35 | 0.25 | 0.15 | 0.66 | 0.55 | 0.34 | 10.0 | 64,038 |
| V2VNet | V+V+I | 0.36 | 0.27 | 0.15 | 0.70 | 0.60 | 0.37 | 20.0 | 76,879 |
| V2VNet | V+2V | 0.32 | 0.23 | 0.13 | 0.79 | 0.74 | 0.47 | 20.0 | 72,773 |
| V2VNet | V+2V+I | 0.32 | 0.23 | 0.13 | **0.81** | **0.75** | **0.50** | 30.0 | 107,432 |
| V2X-ViT | V+I | 0.50 | 0.38 | 0.20 | 0.54 | 0.41 | 0.21 | 0.338 | 2,211 |
| V2X-ViT | V+V | 0.53 | 0.43 | 0.26 | 0.65 | 0.55 | 0.35 | 0.338 | 1,305 |
| V2X-ViT | V+V+I | 0.56 | 0.45 | 0.26 | 0.70 | 0.59 | 0.36 | 0.667 | 9,215 |
| V2X-ViT | V+2V | **0.60** | **0.53** | **0.33** | 0.79 | 0.73 | 0.49 | 0.667 | 7,022 |
| V2X-ViT | V+2V+I | **0.60** | 0.52 | **0.33** | **0.80** | **0.74** | **0.50** | 1.014 | 9,976 |
| V2VAM | V+I | 0.53 | 0.40 | 0.22 | 0.57 | 0.44 | 0.24 | 0.423 | 2,264 |
| V2VAM | V+V | 0.53 | 0.43 | 0.26 | 0.68 | 0.56 | 0.37 | 0.423 | 2,253 |
| V2VAM | V+V+I | 0.58 | 0.47 | 0.27 | 0.74 | 0.63 | 0.39 | 0.846 | 10,301 |
| V2VAM | V+2V | 0.61 | **0.54** | **0.34** | 0.82 | 0.76 | **0.53** | 0.846 | 8,117 |
| V2VAM | V+2V+I | **0.62** | **0.54** | **0.34** | **0.84** | **0.78** | **0.53** | 1.269 | 11,302 |
| CoBEVT | V+I | 0.48 | 0.39 | 0.20 | 0.52 | 0.43 | 0.21 | 0.500 | 2,707 |
| CoBEVT | V+V | 0.50 | 0.41 | 0.26 | 0.64 | 0.55 | 0.37 | 0.500 | 2,393 |
| CoBEVT | V+V+I | 0.54 | 0.44 | 0.25 | 0.70 | 0.60 | 0.37 | 1.000 | 11,059 |
| CoBEVT | V+2V | 0.57 | 0.49 | **0.33** | 0.80 | 0.73 | **0.54** | 1.000 | 8,987 |
| CoBEVT | V+2V+I | **0.59** | **0.50** | 0.32 | **0.82** | **0.75** | **0.54** | 1.500 | 12,381 |
| ERMVP | V+I | 0.61 | 0.46 | 0.24 | 0.65 | 0.51 | 0.26 | 0.346 | 1,730 |
| ERMVP | V+V | 0.61 | 0.49 | 0.30 | 0.76 | 0.63 | 0.42 | 0.346 | 1,730 |
| ERMVP | V+V+I | 0.63 | 0.51 | 0.31 | 0.79 | 0.67 | 0.43 | 0.692 | 3,460 |
| ERMVP | V+2V | **0.66** | **0.57** | **0.37** | **0.87** | 0.80 | **0.57** | 0.692 | 3,460 |
| ERMVP | V+2V+I | 0.64 | 0.56 | 0.36 | **0.87** | **0.81** | **0.57** | 1.038 | 5,190 |
| CoSDH | V+I | 0.57 | 0.43 | 0.23 | 0.58 | 0.44 | 0.24 | 0.0595 | 298 |
| CoSDH | V+V | 0.63 | 0.47 | 0.29 | 0.67 | 0.54 | 0.35 | 0.0595 | 298 |
| CoSDH | V+V+I | 0.68 | 0.53 | 0.32 | 0.72 | 0.62 | 0.39 | 0.1190 | 595 |
| CoSDH | V+2V | 0.74 | **0.61** | 0.40 | 0.79 | 0.72 | 0.51 | 0.1190 | 595 |
| CoSDH | V+2V+I | **0.75** | **0.61** | **0.41** | **0.81** | **0.73** | **0.52** | 0.1785 | 893 |

### Multi-Modal Cooperative Perception (BEVFusion)

| Agent | Modality | BEV @0.3 | BEV @0.5 | BEV @0.7 | 3D @0.3 | 3D @0.5 | 3D @0.7 |
|---|---|---|---|---|---|---|---|
| V | LiDAR | 0.78 | 0.56 | 0.31 | 0.70 | 0.38 | 0.21 |
| V | LiDAR+Cam | 0.80 | 0.57 | 0.33 | 0.72 | 0.42 | 0.23 |
| V+V | LiDAR | 0.81 | 0.65 | 0.39 | 0.75 | 0.54 | 0.22 |
| V+V | LiDAR+Cam | 0.80 | 0.65 | 0.41 | 0.74 | 0.54 | 0.25 |
| V+2V | LiDAR | 0.90 | 0.84 | 0.56 | 0.87 | 0.73 | 0.30 |
| V+2V | LiDAR+Cam | 0.90 | 0.83 | 0.61 | 0.87 | 0.74 | 0.35 |

### Cooperative Motion Prediction

| Model | Agent | minADE@1s | minADE@3s | minADE@5s | minFDE@1s | minFDE@3s | minFDE@5s |
|---|---|---|---|---|---|---|---|
| V2VNet | V | 0.4895 | 2.1648 | 4.4538 | 0.9307 | 5.7344 | 10.6390 |
| V2VNet | V+V | 0.5424 | 1.5611 | 3.5591 | 0.7528 | 4.4820 | 9.1667 |
| V2VNet | V+2V | 0.7610 | 1.3796 | 2.9096 | 1.0079 | 3.4762 | 7.3660 |
| CMP | V | 0.3851 | 0.8421 | 1.4022 | 0.5786 | 1.6125 | 3.0712 |
| CMP | V+V | 0.4076 | 0.9330 | 1.6416 | 0.6143 | 1.8492 | 3.7389 |
| CMP | V+2V | **0.3214** | **0.7252** | **1.2893** | **0.4723** | **1.4551** | **2.9716** |

---

## Coming soon

- **v2 model zoo**: benchmark tables and checkpoints trained on all 30 scenes
- **HD map** annotations
- **Occupancy** labels

## Citation

```bibtex
@inproceedings{CooperScene,
  title={CooperScene: Multi-Modal Cooperative Autonomy Benchmark with C-V2X Communication Characterization},
  author={Bo Wu* and Ruoshen Mo* and Justin Yue and Yanyu Zhang and Janice Nguyen and Guoyuan Wu and Amit Roy-Chowdhury and Matthew J. Barth and Hang Qiu},
  booktitle={European Conference on Computer Vision},
  year={2026},
}
```

## License

This project uses a dual-license model:

- **Code** — everything in this repository is released under the [MIT License](LICENSE).
- **Dataset** — all CooperScene dataset files distributed via
  [Hugging Face](https://huggingface.co/datasets/cisl-hf/CooperScene) (including `mini.zip`
  and the scene archives) are released under the
  [CC BY-NC-SA 4.0 License](DATA_LICENSE).

## Acknowledgements

- [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) — cooperative perception framework
- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) — 3D detection toolbox
- [BEVFusion](https://github.com/mit-han-lab/bevfusion) — multi-modal BEV fusion

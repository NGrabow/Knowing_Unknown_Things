# KnUT: A Benchmark for Knowing Unknown Things in Multi-Modal Sensor Streams

This repository contains the code to reproduce the results of the paper
*"A Benchmark for Knowing Unknown Things in Multi-Modal Sensor Streams"* (KnUT) [KnUT](https://arxiv.org/abs/2612.25570).
It covers the baselines for images and LiDAR, the tracking of out-of-distribution
(OoD) objects, the evaluation protocol, and the tools we used to build the dataset.

KnUT evaluates three tasks:

| Task | What is measured | Metrics |
|---|---|---|
| **OoD detection** | Per-pixel / per-point anomaly scores | FPR95, TPR5, AP, mF1, sIoU, PPV |
| **OoD tracking** | Consistent instance IDs of OoD objects over time | MOTA, MOTP, MT, PT, ML, IDSW |
| **Early recognition** | How early in a sequence an object is first recognised | First visibility (FV) |

## Repository overview

| Folder | Purpose | Entry point | Needed to reproduce the paper results? |
|---|---|---|---|
| [knut_ood_image_baselines/](knut_ood_image_baselines/) | Image OoD baselines: Max-Softmax, Entropy-Max, SynBoost | `inference.py` | Yes (images) |
| [uno_tracking/](uno_tracking/) | Tracking of UNO anomaly score maps (connected components + Kalman/SORT-style tracker) | `run_pipeline.py` | Yes (UNO baseline) |
| [knut_ood_lidar_baseline/](knut_ood_lidar_baseline/) | LiDAR OoD baselines on Mask4Former3D: Max-Softmax, RbA, Max-Entropy | `lidar_baseline.py` | Yes (LiDAR) |
| [knut_ood_tracking_baseline/](knut_ood_tracking_baseline/) | Tracking of binarised OoD predictions, for images and LiDAR | `run_tracking.py`, `lidar_tracking.py` | Yes (tracking) |
| [evaluation_protocol_knut/](evaluation_protocol_knut/) | Evaluation of detection, tracking and early recognition | `evaluate_main.py` (images), `evaluate_lidar_main.py` (LiDAR) | Yes |
| [labeling_pipeline/](labeling_pipeline/) | Tools used to create the KnUT annotations (VLTSeg, SAM3, Labelme, Segments.ai) | see folder README | No, dataset creation only |
| [anonymization/](anonymization/) | Face and license-plate anonymisation of the images | `face_license_plate_anomyzation_script.py` | No, dataset creation only |

Each folder has its own README with setup details and further options.

## Pipeline

The baselines, tracking and evaluation run in this order:

```
                 ┌──────────────────────────────┐
  KnUT images ──►│ knut_ood_image_baselines     │── anomaly score maps (.npy) ──┐
                 └──────────────────────────────┘                               │
                                                                                 ├──► 1. OoD detection
                 ┌──────────────────────────────┐                               │      (evaluation_protocol_knut)
  KnUT LiDAR ───►│ knut_ood_lidar_baseline      │── per-point scores ───────────┘
                 └──────────────────────────────┘
                                 │
                                 ▼  binarise with a threshold
                 ┌──────────────────────────────┐
                 │ knut_ood_tracking_baseline   │── instance-ID maps (.npy / .ply) ──► 2. OoD tracking
                 │ (UNO: uno_tracking)          │                                     3. Early recognition
                 └──────────────────────────────┘                                        (evaluation_protocol_knut)
```

Detection is evaluated on the continuous anomaly scores. Tracking and early
recognition are evaluated **only** on instance-ID maps, where 0 is background and
each tracked object keeps one ID across frames. No anomaly scores are needed for them.

## Dataset

<!-- TODO: add download link and licence of the KnUT dataset -->

The code expects the KnUT splits (`val`, `test`) in the following layout:

```
<image_data_split>/
├── camera_frame.json                 # first/last frame and distance per instance
└── clip_ood_<N>/
    ├── rgb_records/rgb_anonymisation/*.png   # anonymised RGB images
    ├── instances/*.png                       # OoD instance masks (IDs 1..7)
    └── sam3_labels/*.png                     # semantic / OoD labels

<lidar_data_split>/
├── lidar_frame.json
└── clip_ood_<N>/
    └── lidar_instances/lidar_cls_<frame>.ply
```

`camera_frame.json` and `lidar_frame.json` are part of the dataset. They were created with
`evaluation_protocol_knut/add_distance_frame_information.py`.

## Pretrained weights

The weights are not stored in this repository. Download them from the original sources.

**Image baselines**: save them in `knut_ood_image_baselines/pretrained_weights/`:

| Baseline | Download | Save as |
|---|---|---|
| Max-Softmax | [DeepLabV3+ WideResNet38 (Cityscapes)](https://uni-wuppertal.sciebo.de/s/WVFTc4ka37xASZV/download) | `DeepLabV3+_WideResNet38_baseline.pth` |
| Entropy-Max | [DeepLabV3+ WideResNet38 (entropy maximised)](https://uni-wuppertal.sciebo.de/s/kCgnr0LQuTbrArA/download) | `DeepLabV3+_WideResNet38_epoch_4_alpha_0.9.pth` |
| SynBoost | [models.tar](http://robotics.ethz.ch/~asl-datasets/Dissimilarity/models.tar) | extract to `synboost_models/` |

```bash
cd knut_ood_image_baselines/pretrained_weights
wget -O DeepLabV3+_WideResNet38_baseline.pth           https://uni-wuppertal.sciebo.de/s/WVFTc4ka37xASZV/download
wget -O DeepLabV3+_WideResNet38_epoch_4_alpha_0.9.pth  https://uni-wuppertal.sciebo.de/s/kCgnr0LQuTbrArA/download
mkdir -p synboost_models && wget -qO- http://robotics.ethz.ch/~asl-datasets/Dissimilarity/models.tar | tar -x -C synboost_models
```

`synboost_models/` must contain the folders `image-segmentation/`, `image-synthesis/` and `image-dissimilarity/`.

**LiDAR baselines**: [59p1pq_ens0.ckpt](https://omnomnom.vision.rwth-aachen.de/data/stu_checkpoints/59p1pq_ens0.ckpt)
(Mask4Former3D, STU ensemble model 0). Set its path as `ckpt_path` in
`knut_ood_lidar_baseline/conf/config_panoptic_3d_knut.yaml`.

**UNO**: reproduce the anomaly score maps with the authors' code,
[Open-set-M2F](https://github.com/matejgrcic/Open-set-M2F), then run `uno_tracking/`.

**Labelling pipeline only** (not needed to reproduce the results):

| Model | Download |
|---|---|
| EVA-CLIP backbone for VLTSeg | [EVA02_CLIP_L_psz14_s4B.pt](https://huggingface.co/QuanSun/EVA-CLIP/resolve/main/EVA02_CLIP_L_psz14_s4B.pt) |
| VLTSeg fine-tuned on Cityscapes → KnUT | provided under [Finetuned_checkpoint.pt](https://tubcloud.tu-berlin.de/s/BP4GB9zLTxncfFB) |

## Reproducing the results

### 1. Run a baseline

**Images** (see [knut_ood_image_baselines/README.md](knut_ood_image_baselines/README.md)):

```bash
cd knut_ood_image_baselines
python inference.py --method entropy_max --data-dir <image_data_split>
# writes anomaly_p/<split>_out/entropy_max/clip_ood_<N>/*.npy
```

**LiDAR** (see [knut_ood_lidar_baseline/README.md](knut_ood_lidar_baseline/README.md)):
set the paths in `conf/config_panoptic_3d_knut.yaml`, `conf/data/knut_ood.yaml` and
`utils/utils.py`, then run

```bash
cd knut_ood_lidar_baseline
python lidar_baseline.py
```

### 2. Track the OoD objects

**Images and LiDAR** (see [knut_ood_tracking_baseline/README.md](knut_ood_tracking_baseline/README.md)):
binarise the anomaly scores with a threshold, then run the tracker. The binarisation
step is at the top of `run_tracking.py` / `lidar_tracking.py`. Set the paths and the
method name in the script.

```bash
cd knut_ood_tracking_baseline
python run_tracking.py      # images  -> tracking_<method>/clip_ood_<N>/*.npy
python lidar_tracking.py    # LiDAR   -> tracking/
```

**UNO** (see [uno_tracking/README.md](uno_tracking/README.md)):

```bash
cd uno_tracking
python run_predict.py --knut-dir <dataset-root> --score-maps-dir <uno-score-maps> \
    --split test --preds-root <output-dir>
# writes <output-dir>/tracking_uno/clip_ood_<N>/*.npy
# evaluate with: evaluate_main.py --prediction_path <output-dir> --model_name uno
```

### 3. Evaluate

See [evaluation_protocol_knut/README.md](evaluation_protocol_knut/README.md).

**Images:**

```bash
cd evaluation_protocol_knut
python evaluate_main.py --prediction_path <pred_root> --output_path <results_dir> \
    --model_name entropy_max --task ood_detection,ood_tracking
```

- `ood_detection` reads `<pred_root>/<model_name>/clip_ood_<N>/*.npy` (anomaly scores).
- `ood_tracking` reads `<pred_root>/tracking_<model_name>/clip_ood_<N>/*.npy` (instance IDs)
  and also computes first visibility.
- Omit `--task` to run both. Either task can also run alone.
- Results are printed and saved as tables in `<results_dir>`. The folder must exist.

**LiDAR:**

```bash
cd evaluation_protocol_knut
python evaluate_lidar_main.py --prediction_path <pred_root> --output_path <results_dir> \
    --model_name <method> --task ood_detection,ood_tracking
```

Tracking reads `<pred_root>/tracking`. First visibility for LiDAR is computed
separately with `evaluate_first_visibility.py`.

## Acknowledgements

This code builds on the following repositories. Please also cite them and respect their licences.
Code from road-anomaly-benchmark, meta-ood and Obstacle-Sequence-Challenge is included with the
permission of their authors.

| Used in | Original repository | Licence |
|---|---|---|
| Image baselines | [SegmentMeIfYouCan / road-anomaly-benchmark](https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark) | used with permission |
| Image baselines (Entropy-Max) | [meta-ood](https://github.com/robin-chan/meta-ood) | used with permission |
| Image baselines (DeepLabV3+) | [NVIDIA semantic-segmentation (sdcnet)](https://github.com/NVIDIA/semantic-segmentation/tree/sdcnet), [deeplab_v3](https://github.com/sthalles/deeplab_v3), [inplace_abn](https://github.com/mapillary/inplace_abn), [cityscapesScripts](https://github.com/mcordts/cityscapesScripts) | BSD-3-Clause, MIT, BSD-3-Clause, own licence |
| Image baselines (SynBoost) | [SynBoost](https://github.com/giandbt/SynBoost), [SPADE](https://github.com/NVlabs/SPADE) | MIT, CC BY-NC-SA 4.0 |
| UNO score maps | [Open-set-M2F](https://github.com/matejgrcic/Open-set-M2F) | see repository |
| LiDAR baselines | [STU dataset / Mask4Former3D](https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D) | MIT |
| Tracking baseline | [OOD-Tracking](https://github.com/kmaag/OOD-Tracking) | MIT |
| Detection metrics | [ISSU benchmark](https://github.com/vojirt/benchmark_issu) | see repository |
| Tracking metrics | [Obstacle-Sequence-Challenge](https://github.com/kmaag/Obstacle-Sequence-Challenge) | used with permission |
| Labelling | [VLTSeg](https://github.com/VLTSeg/VLTSeg), [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), [SAM3](https://github.com/facebookresearch/sam3), [Labelme](https://github.com/wkentaro/labelme) | MIT, Apache-2.0, SAM License, GPL-3.0 |
| Anonymisation | [InsightFace](https://github.com/deepinsight/insightface), [Ultralytics](https://github.com/ultralytics/ultralytics), [dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer) | see repositories |

## Licence

The code in this repository is released under the [MIT License](LICENSE). Code adapted from
other repositories keeps the licence of its original authors (see Acknowledgements).
Pretrained weights are subject to the licences of their original sources.

## Citation

<!-- TODO: add BibTeX once the paper is published -->

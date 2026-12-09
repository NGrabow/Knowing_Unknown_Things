# Evaluation protocol for the KnUT image and LiDAR baselines

KnUT evaluates three tasks:

| Task | Input | Metrics |
|---|---|---|
| **OoD detection** | Anomaly score per pixel / point | FPR95, TPR5, AP, mF1, sIoU, PPV |
| **OoD tracking** | Instance-ID map per frame (0 = background, one ID per tracked object) | MOTA, MOTP, MT, PT, ML (LiDAR: MOTP, MT, PT, ML, IDSW) |
| **Early recognition** | Same instance-ID maps as tracking | First visibility (FV); for LiDAR also highest distance (HD) |

OoD detection is adapted from [ISSU](https://github.com/vojirt/benchmark_issu/tree/main/benchmark/metrics),
OoD tracking from [Obstacle-Sequence-Challenge](https://github.com/kmaag/Obstacle-Sequence-Challenge).
The early-recognition metrics are introduced in KnUT.

## Folder structure

```
evaluate_main.py                   # Images: detection, tracking and early recognition in one run
evaluate_lidar_main.py             # LiDAR: detection and tracking
evaluate_first_visibility.py       # Early-recognition metrics (FV, HD); run directly for LiDAR
evaluate_ood_metrics.py            # Detection metrics (images)
evaluate_tracking_instances.py     # Tracking metrics (images)
evaluate_lidar_ood.py              # Detection metrics (LiDAR)
evaluate_lidar_tracking.py         # Tracking metrics (LiDAR)
add_distance_frame_information.py  # Created camera_frame.json / lidar_frame.json (already part of the dataset)
```

## Images

Set the dataset path in `evaluate_main.py` (`data_dir`), then run:

```bash
python evaluate_main.py --prediction_path <pred_root> --output_path <results_dir> \
    --model_name <method> --task ood_detection,ood_tracking
```

| Argument | Meaning |
|---|---|
| `--prediction_path` | Folder with the predictions of all methods |
| `--model_name` | Method name, e.g. `entropy_max`, `synboost`, `uno` |
| `--task` | `ood_detection`, `ood_tracking`, or both separated by a comma. Default: both. |
| `--output_path` | Folder for the result tables. It must already exist. |

Expected predictions:

```
<pred_root>/
├── <model_name>/clip_ood_<N>/*.npy            # ood_detection: anomaly score maps (H x W)
└── tracking_<model_name>/clip_ood_<N>/*.npy   # ood_tracking: instance-ID maps (H x W), one file per annotated frame
```

The files in a clip are matched to the ground-truth frames by sorted file name.
For UNO, `uno_tracking` writes the instance-ID maps to `<preds_root>/tracking_uno/`, so use
`--prediction_path <preds_root> --model_name uno`.

Early recognition is computed automatically with `ood_tracking`. Each task can also run alone.
The results are printed and saved per object size (`small`, `medium`, `large`, `all`):

- `<model_name>_<size>_ood_detection_table.txt` (LaTeX)
- `<model_name>_<size>_ood_tracking_table.txt` (tracking + early recognition)

## LiDAR

Set the dataset path (`data_base_path`) and the clip list (`sequences`) in `evaluate_lidar_main.py`, then run:

```bash
python evaluate_lidar_main.py --prediction_path <pred_root> --output_path <results_dir> \
    --model_name <method> --task ood_detection,ood_tracking
```

Tracking reads the instance-ID point clouds from `<pred_root>/tracking`.

Early recognition for LiDAR is computed separately: set the paths and the method name at the end of
`evaluate_first_visibility.py` and run

```bash
python evaluate_first_visibility.py
```

It reads `<tracking_dir>/clip_ood_<N>/<method>_*.npy` and writes `ood_time_metrics_<method>.txt`
into the LiDAR data folder.

## Validation and test split

All size and distance thresholds are set for the **validation** split. To evaluate on the test split,
change them in `evaluate_main.py` (`size_tracking`, `size_detection`) and in
`evaluate_first_visibility.py` (`huge` / `small`), and set the test data path.

## Licence and origin

The code in this folder is released under the [MIT License](LICENSE). Parts are adapted from the repositories below; the Obstacle-Sequence-Challenge code is released here with the permission of its authors:

| File(s) | Adapted from | Original licence |
|---|---|---|
| `evaluate_ood_metrics.py`, sIoU part of `evaluate_lidar_ood.py` | [ISSU benchmark](https://github.com/vojirt/benchmark_issu) | see repository |
| `evaluate_tracking_instances.py`, `evaluate_lidar_tracking.py` | [Obstacle-Sequence-Challenge](https://github.com/kmaag/Obstacle-Sequence-Challenge) | used with permission of the authors |
| `utils.py` | Krzysztof Lis, via [road-anomaly-benchmark](https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark) | MIT (notice kept in the file) |

The early-recognition metrics in `evaluate_first_visibility.py` are new in KnUT.

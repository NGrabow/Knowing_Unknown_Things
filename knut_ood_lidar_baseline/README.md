# OoD Baseline for LiDAR

Three out-of-distribution (OoD) baselines for KnUT dataset:
* 'Max_softmax'
* 'RbA'
* 'Max_entropy'

Each baseline writes its scores with its own file prefix. Use this prefix as the method name
in `knut_ood_tracking_baseline/lidar_tracking.py` and as `--model_name` in the evaluation:

| Baseline | Output file | Method name |
|---|---|---|
| Max-Softmax | `softmax_max_<frame>.txt` | `softmax_max` |
| RbA | `rba_<frame>.txt` | `rba` |
| Max-Entropy | `entropy_<frame>.txt` | `entropy` |

adapted from [STU_dataset/Mask4Former3D](https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D)

## Setup
For setup the Code we refer to https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D.
Espacially the [MinkowskiEnging](https://github.com/NVIDIA/MinkowskiEngine) has to be reinstalled.
Change the paths in conf/config_panoptic_3d_knut.yaml, conf/data/knut_ood.yaml, and utils.utils.py. 

## Repository Structure

```
lidar_basline.py       #runs the baselines 
pq_trainer.py          #load model and do the testing steps
```

## How to run
`lidar_baseline.py` is the main file. When paths are set and the dataset is downloaded, the script can directly run with:

```bash
python lidar_baseline.py
```

## Licence and origin

The code in this folder is released under the [MIT License](LICENSE). It is adapted from [STU dataset / Mask4Former3D](https://github.com/kumuji/stu_dataset/tree/main/Mask4Former3D) (MIT).
Files with a "Copyright (c) Facebook, Inc. and its affiliates" header (`models/matcher.py`, `models/modules/helpers_3detr.py`) keep their original notice and licence.
The checkpoint `59p1pq_ens0.ckpt` is provided by the STU authors.

# OoD Segmentation Methods

Three out-of-distribution (OoD) / road-obstacle segmentation baselines for KnUT dataset:
* `Max_softmax`
* `Entropy_max`
* `SynBoost`

adapted from [SegmentMeIfYouCan/road-anomaly-benchmark](https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark):`some_methods_inference_public.py`. 
## Setup

```bash
conda create -y -n ood_segmentation python=3.10
conda activate ood_segmentation
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install numpy<2
pip install pillow matplotlib ipykernel tqdm
```

## Repository structure

```
inference.py             # runs a chosen baseline over a directory of images
smiyc_baselines.py       # Max_softmax / Entropy_max / SynBoost classes
utils.py                 # model loading, softmax/entropy helpers, score-map I/O
image_segmentation/      # DeepLabV3+ (WideResNet38) segmentation network
image_synthesis/         # SPADE/pix2pix-style resynthesis network (SynBoost)
image_dissimilarity/     # dissimilarity network + input encoding (SynBoost)
```

## How to run

`inference.py` is the main file to run. 
It reads images from KnUT data directory laid out as 
`<data-dir>/clip_ood_<N>/rgb_records/rgb_anonymisation/*.png`
and writes per-image anomaly score maps as `.npy` files.

**Example**:
```bash
python inference.py --method max_softmax --data-dir knut_val
```

**Arguments**:
- `--method`: `max_softmax`, `entropy_max`, or `synboost`
- `--data-dir`: directory containing `clip_ood_<N>` subdirectories
- `--clip-num` (optional): process only `clip_ood_<N>`; default is every clip found in `--data-dir`
- `--output-dir` (optional): default is `anomaly_p/<data-dir name>_out/<method>`

Local checkpoints are expected under `pretrained_weights/`:
- `pretrained_weights/DeepLabV3+_WideResNet38_baseline.pth` (`Max_softmax`)
- `pretrained_weights/DeepLabV3+_WideResNet38_epoch_4_alpha_0.9.pth` (`Entropy_max`)
- `pretrained_weights/synboost_models/{image-segmentation,image-synthesis,image-dissimilarity}/...` (`SynBoost`)

(override via `--max-softmax-checkpoint`, `--entropy-max-checkpoint`, `--synboost-weights-dir`):

## Licence and origin

The code written for KnUT in this folder is released under the [MIT License](LICENSE). Most of the code is adapted from the repositories below. The road-anomaly-benchmark and meta-ood code is released here with the permission of their authors; all other parts keep their original licence:

| Part | Adapted from | Original licence |
|---|---|---|
| `smiyc_baselines.py`, `utils.py`, `inference.py` | [road-anomaly-benchmark](https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark) | used with permission of the authors |
| Entropy-Max | [meta-ood](https://github.com/robin-chan/meta-ood) | used with permission of the authors |
| `image_segmentation/` | [NVIDIA semantic-segmentation (sdcnet)](https://github.com/NVIDIA/semantic-segmentation/tree/sdcnet) | BSD-3-Clause |
| `image_segmentation/network/deepv3.py` | [deeplab_v3](https://github.com/sthalles/deeplab_v3) | MIT (notice kept in the file) |
| `image_segmentation/network/wider_resnet.py` | [mapillary/inplace_abn](https://github.com/mapillary/inplace_abn) | BSD-3-Clause (notice kept in the file) |
| `image_segmentation/datasets/cityscapes_labels.py` | [cityscapesScripts](https://github.com/mcordts/cityscapesScripts) | see its [license.txt](https://github.com/mcordts/cityscapesScripts/blob/master/license.txt) |
| `image_dissimilarity/`, `image_synthesis/` | [SynBoost](https://github.com/giandbt/SynBoost) | MIT |
| `image_synthesis/models/networks/` (parts) | [SPADE](https://github.com/NVlabs/SPADE), via SynBoost | CC BY-NC-SA 4.0 (non-commercial) |

The pretrained weights are subject to the licences of their original sources.

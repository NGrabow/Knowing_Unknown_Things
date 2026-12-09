# Labeling Pipeline for Images and LiDAR

As stated in the paper we have five steps for Labeling. 

1.: Pre-labeling via [VLTSeg](https://github.com/VLTSeg/VLTSeg)
2.: Rectification of Pre-labeling images in semantic segmentation and OoD instance annotation via [SAM3](https://github.com/facebookresearch/sam3) or manually via [Labelme](https://github.com/wkentaro/labelme/tree/main).
3.: Removing artifacts from pre-labeling 
4.: Label LiDAR with instance annotation 
5.: Map instance annotation to OoD annotations for LiDAR

## Setup:
For VLTSeg: 
Install the Gitrepository from [VLTSeg](https://github.com/VLTSeg/VLTSeg)
```bash
    export PATH=/usr/local/cuda-12.1/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
```

For SAM3:
Install the Gitrepository from [SAM3]((https://github.com/facebookresearch/sam3) )

For manually labeling: 
Install the Gitrepository from [Labelme]((https://github.com/wkentaro/labelme/tree/main))

For LiDAR: We use [SegmentsAI](https://app.segments.ai). For academic researchers it is free. 

## Repository structure
```
Folder VLTSeg                    # provides mainly the repository, however it also provides the KnUT configs. 
VLTSeg/tools/test.py             # Main script to generate the pre-labeling annotations
sam3_videotracker_singleclick.py # Main script for using sam3 as labeling tool
export_json.py                   # Main change for obtaining overlap between pre-labeling and manually labeling of Labelme
expand_mask_for_sub_wrong_ids.py # Main script for Removing artifacts from pre-labeling
label_lidar.py                   # Map instance labels from images to LiDAR
upload_prelabel_segmentsai.py    # Script for upload the pre-labeld version for LiDAR to SegmentsAI
manual_label_lidar.py            # Map instance annotation to OoD annotation for LiDAR
```

## How to run
1. Pre-labeling with VLTSeg
```bash
 bash tools/dist_test.sh ./VLTSeg/configs/mask2former_evaclip_2xb4_20k_cityscapes2knut_pseudolabel.py ./VLTSeg/checkpoints/cityscapes_finetuned.pth 2 --work-dir workdir --out /labeldir/label_new
 ```
2. Rectification of Pre-labeling images in semantic segmentation and OoD instance annotation
 
 2.1 Start SAM3, therefore change the classes which you want to re-annotate, type the instance path and vltseg path. Instances are only needed for OoD objects and can be started/ended with true/false. On a desktop you can click to the objects and start the labeling process.

 ```bash
 python sam3_videotracker_singleclik.py
 ``
 
 2.2 Change /labelme/labelme/cli/export_json.py to the version provided here. Start manual labeling via labelme. If done overlay it via:
 ``` bash
 python export_json.py -jf path/to/images -o path/to/save (after labelme) -l /path/to/pre-labeling
```

3. Removing artifact from pre-labeling
Use expand_mask_for_sub_wrong_ids.py by changing the paths, and generate the mask and then the overlap. Both can be done in the same way, or via comment one of both task out, step by step. 
```bash
python expand_mask_for_sub_wrong_ids.py
```

4. Label LiDAR with instance annotation
4.1 Use label_lidar for a preannotation. Change therefore the paths.
```bash
python label_lidar.py
```
4.2. Then upload the pre-labeled LiDAR data to [SegmentsAI]((https://app.segments.ai)) and label manually. 

5. Map instance annotation to OoD annotation for LiDAR. This will be done together with the saving of the instance data from SegmentsAI
```bash
python manual_label_lidar.py
```



## Licence and origin

The code in this folder is released under the [MIT License](LICENSE), with these exceptions:

| Part | Origin | Licence |
|---|---|---|
| `VLTSeg/` | [VLTSeg](https://github.com/VLTSeg/VLTSeg) | MIT, see [VLTSeg/LICENSE.md](VLTSeg/LICENSE.md). The VLTSeg checkpoints are CC BY-NC 4.0. |
| `VLTSeg/tools/` | [OpenMMLab / MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Apache-2.0 |
| `export_json.py` | [Labelme](https://github.com/wkentaro/labelme) | GPL-3.0 |

External tools used but not included: [SAM3](https://github.com/facebookresearch/sam3) (SAM License), [Labelme](https://github.com/wkentaro/labelme) (GPL-3.0), [Segments.ai](https://segments.ai) (commercial service, free for academic use).

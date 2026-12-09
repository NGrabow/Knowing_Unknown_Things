# Anonymization of KnUT image data

## Setup 

Install [Insightface](https://github.com/deepinsight/insightface), [SAM3](https://github.com/facebookresearch/sam3) and [Dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer) save them under models. 
Further more use images from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) for face anonymization and add them to `license_plate_anon/data/face_library/`.

The face embeddings (`face_library_embeddings_normed.csv`) are not included, because they are derived from CelebA.
Create them once from your own CelebA copy: list the chosen images in `face_library_picks.csv` (column `filename`, CelebA image ID),
then uncomment the block "generate face_library_embeddings_normed.csv" at the top of `face_license_plate_anomyzation_script.py`, set its paths and run it.

## How to run
The pipeline contains 4 different steps: 
1. Automatic anonymization of faces and license plates
```bash
python face_license_plate_anomyzation_script.py path/to/sequence
```

2. Manual reanonymization 
2.1 For license plate remove blurring (can occurs for sign):
controls: mouse left-click select blurred polygon | p preview | s save | + next frame | - previous frame | esc quit
```bash
python manual_remove_blur.py --target path/to/image_should_blurring_removed.png
```

2.2 For license plate blurring
controls: mouse left-click set point | u undo | p preview | s save | + next frame | - previous frame | esc quit
```bash
 python manual_blur.py --target path/to/image_should_be_blurred.png
```

2.3 For face swapping
controls: mouse left-click set point | u undo | p preview | s save | n next (new source/target) | + next frame same source | - previous frame same source | esc quit
```bash
python manual_faceswap.py --source /path/to/face_library/face.png --target path/to/image_face_swapping.png
```


## Licence and origin

The code in this folder is released under the [MIT License](LICENSE).

The following external tools and models are **not** part of this folder. They are used under their own licences:
- [InsightFace](https://github.com/deepinsight/insightface): face detection and face swapping. The model `inswapper_128.onnx` is for non-commercial research only.
- [SAM3](https://github.com/facebookresearch/sam3): SAM License.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics): license-plate detection and BoT-SORT tracking (AGPL-3.0). `license_plate_anon/configs/botsort_reid_on_newthre_0.5.yaml` is based on the Ultralytics tracker config.
- [dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer)
- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html): source of the face library, for non-commercial research only.

import argparse
import os
import os.path as osp

import imgviz
import numpy as np
import numpy.typing as npt
import PIL.Image
from loguru import logger

from labelme import utils
from labelme._label_file import LabelFile
'''
Code adapted from https://github.com/wkentaro/labelme/tree/main
'''

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-jf","--json_files", default = None)
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("-l", "--label_dir", default = None)
    args = parser.parse_args()

    json_file = args.json_files

    if args.out is None:
        out_dir = osp.splitext(osp.basename(json_file))[0]
        out_dir = osp.join(osp.dirname(json_file), out_dir)
    else:
        out_dir = args.out
    if not osp.exists(out_dir):
        os.mkdir(out_dir)
    if args.label_dir is None:
        label_dir = osp.splitext(osp.basename(json_file))[0]
        label_dir = osp.join(osp.dirname(json_file), label_dir)
    else:
        label_dir = args.label_dir
    for root, dir, files in os.walk(json_file):
        if root==json_file:
            for file in files: 
                print(file)
                if file.endswith('.json'):
                    json_file_path = os.path.join(json_file,file)
                    label_file: LabelFile = LabelFile(filename=json_file_path)

                    image: npt.NDArray[np.uint8] = utils.img_data_to_arr(label_file.imageData)

                    label_name_to_value = {"_background_": 0}
                    for shape in sorted(label_file.shapes, key=lambda x: x["label"]):
                        label_name = shape["label"]
                        if label_name in label_name_to_value:
                            label_value = label_name_to_value[label_name]
                        else:
                            label_value = len(label_name_to_value)
                            label_name_to_value[label_name] = shape['group_id']#label_value
                    filename = json_file_path.split('/')[-1].split('.')[0]
                    try:
                        lbl, ins = utils.shapes_to_label(image.shape, label_file.shapes, label_name_to_value, os.path.join(label_dir, f'{filename}.png'))
                    except: 
                        print(f'failes: {filename}')
                        lbl, ins = utils.shapes_to_label(image.shape, label_file.shapes, label_name_to_value, os.path.join(label_dir, f'{filename}.png'))
                        break
                    #print(np.shape(lbl))
                    try:
                        label_names = [None] * (max(label_name_to_value.values()) + 1)
                        for name, value in label_name_to_value.items():
                            label_names[value] = name  # type: ignore[call-overload]
                    except: 
                        print(f'label names failed: {filename}')
                        break
                    
                    utils.lblsave(osp.join(out_dir, f"{filename}.png"), lbl)
                    logger.info(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()

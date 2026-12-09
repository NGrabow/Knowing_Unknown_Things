from segments import SegmentsClient, SegmentsDataset
from segments.typing import PointcloudSegmentationLabelAttributes
import json
import open3d.core as o3c
import open3d as o3d
import numpy as np
import os
import tqdm
import time
api_key = "yourapikey"
client = SegmentsClient(api_key)

dataset_identifier = 'username/datasetname'
name = 'ground-truth'
dataset = client.get_dataset(dataset_identifier)
samples = client.get_samples(dataset_identifier)


lidar_path=('path/to/lidar_instances')
for sample in tqdm.tqdm(samples):
    file_name = sample.name

    file_name = file_name.split('_')[0]+'_'+'cls'+'_'+file_name.split('_')[-1]
    lidar_file = os.path.join(lidar_path, file_name)
    pcd = o3d.t.io.read_point_cloud(lidar_file)
    labels_vlt = pcd.point['class_id'].cpu().numpy().reshape(-1)
    attributes = {'format_version': '0.1', 'annotations': [], 'image_attributes':{}, 'point_annotations': []}
    cls_ids = np.unique(labels_vlt)
    for i, l in enumerate(cls_ids):

        attributes['annotations'].append({'id': i+1, 'category_id': int(l+1), 'attributes': {}})

    for points_idx, cls in enumerate(labels_vlt):
        attributes['point_annotations'].append(int(np.where(cls_ids == cls)[0]+1))

    labelattributes = PointcloudSegmentationLabelAttributes(annotations = attributes['annotations'], image_attributes={}, 
                        point_annotations=attributes['point_annotations'], format_version='0.1')

    labels_new = sample.add_label(labelset='ground-truth',attributes = labelattributes)
    sample.update(name = sample.name)

from segments import SegmentsClient
import json
import open3d.core as o3c
import open3d as o3d
import numpy as np
import os
import tqdm

clip_id = []
api_key = "apikeyof_segmentsai"
source_path = "path/of/lidar/data"
for cl_id in clip_id:
    print(cl_id)
    clip_path = f"clip_ood_{cl_id}"
    lidar_path = f'{source_path}/{clip_path}/lidar_instances'
    save_path_inst = f'{source_path}/{clip_path}/lidar_instances_manual/'
    save_path_sem = f'{source_path}/{clip_path}/lidar_classes_manual'
    semseg = False
    client = SegmentsClient(api_key)

    dataset_identifier = f'username/instances_clip_{cl_id}'
    dataset = client.get_dataset(dataset_identifier)
    samples = client.get_samples(dataset_identifier)
    os.makedirs(save_path_inst, exist_ok = True)
    os.makedirs(save_path_sem, exist_ok=True)
    for sample in tqdm.tqdm(samples):
        file_name = sample.name
        file_name = file_name.split('_')[0]+'_'+'cls'+'_'+file_name.split('_')[-1]
        lidar_file = os.path.join(lidar_path,file_name)
        save_lidar_inst = os.path.join(save_path_inst, file_name)
        save_lidar_sem = os.path.join(save_path_sem,file_name)
        pcd = o3d.t.io.read_point_cloud(lidar_file)

        labels_inst = pcd.point['class_id'].cpu().numpy().reshape(-1)
        labels_sem = labels_inst.copy()
        try:
            label = client.get_label(sample.uuid)

            annotations = client.get_label(sample.uuid).attributes.point_annotations

            annotation_to_category = {
                ann.id: ann.category_id
                for ann in label.attributes.annotations
            }

            for point_idx, annotation_id in enumerate(annotations):
                if annotation_id != 1:
                    labels_inst[point_idx] = annotation_to_category[annotation_id]-1
                    labels_sem[point_idx] = 35
                else:
                    labels_inst[point_idx] = 0
                    labels_sem[point_idx] = 0

            labels_inst = labels_inst.reshape(-1, 1)
            labels_sem = labels_sem.reshape(-1,1)
            pcd.point['class_id'] = o3c.Tensor(labels_inst, dtype=o3c.Dtype.Int32)

            o3d.t.io.write_point_cloud(save_lidar_inst, pcd)

            pcd.point['class_id'] = o3c.Tensor(labels_sem, dtype=o3c.Dtype.Int32)
            o3d.t.io.write_point_cloud(save_lidar_sem, pcd)
        except:
            print(f'No labels in {file_name}')
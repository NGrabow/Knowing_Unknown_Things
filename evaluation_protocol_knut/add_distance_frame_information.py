import numpy as np
import matplotlib.pyplot as plt
import cv2
import open3d as o3d
from pathlib import Path
import glob
import json
import os
'''
Open Path and define a json file
Open each clip seperatly 
Measure the distances, N_i_c, N_f_c and N_i_l, N_f_l write them into the json file and save the json file
such that further clips only be added 

json_file should look like this:
clip_name
    |
    instances1
            |
            distance: beginn: d_i
                      final : df
            |
            frames_camera: beginn: N_i_c
                           final: N_f_c
            |
            frames_lidar: beginn: N_i_l
                          final: N_f_l
    |
    instances2
            |
            distance: beginn: d_i
                      final: d_f
            |
            frames_camera: beginn: N_i_c
                           final: N_f_c
            |
            frames_lidar: beginn: N_i_l
                          final: N_f_l
clip_name2...
'''
clip_path_images = Path('path/to/image/data')
clip_path_lidar = Path('path/to/lidar/data')
for clip_nr, clip in enumerate(clip_path_images.iterdir()):
    if not clip.is_dir():
        continue
    camera_instance_list = []
    lidar_instance_list = []
    clip_lidar = Path(os.path.join(str(clip_path_lidar),f'{str(clip).split("/")[-1]}'))
    for ins_c in clip.glob('./instances/*.png'):
        camera_instance_list.append(ins_c)
    for ins_l in clip_lidar.glob('./lidar_instances/*.ply'):
        lidar_instance_list.append(ins_l)
    clip_name = str(clip).split('/')[-1]
    if clip_nr == 0:
        information_camera = {'clip': {str(clip_name): {}}}
        information_lidar = {'clip': {str(clip_name): {}}}
  
    else:
        information_camera['clip'].update({f'{clip_name}':{}})
        information_lidar['clip'].update({f'{clip_name}': {}})
    number_lidar = {'clip': {str(clip_name): {}}}
    camera_inst_list = []
    lidar_inst_list = []
    for c, c_ins in enumerate(sorted(camera_instance_list)):
        image = cv2.imread(c_ins, cv2.IMREAD_GRAYSCALE)
        ins = np.unique(image)
        for i in ins:
            if i == 0:
                continue
            else:
                if i not in camera_inst_list:
                    camera_inst_list.append(i)
                    information_camera['clip'][str(clip_name)].update({str(i): {'N_i': c}})
        for j in camera_inst_list:
            if j not in ins:

                information_camera['clip'][str(clip_name)][str(j)].update({'N_f': c-1})
            elif  c == (len(camera_instance_list)-1):
                information_camera['clip'][str(clip_name)][str(j)].update({'N_f': c})
    sorted_lidar_instance_list = sorted(lidar_instance_list.copy())
    for l, l_ins in enumerate(sorted_lidar_instance_list):
        pcd = o3d.t.io.read_point_cloud(l_ins)
        points_3d = pcd.point['positions'].numpy().astype(np.float32)
        classes = pcd.point['class_id'].numpy().astype(np.int32)
        ins = np.unique(classes)
        for i in ins:
            if i == 0:
                continue
            else:
                number_lidar['clip'][str(clip_name)].setdefault(str(i), []).append(l)

    for i in list(number_lidar['clip'][str(clip_name)].keys()):
        if i == 0:
            continue
        else:
            number_frames_inst = number_lidar['clip'][str(clip_name)][str(i)]
            pcd = o3d.t.io.read_point_cloud(sorted_lidar_instance_list[number_frames_inst[0]])
            points_3d = pcd.point['positions'].numpy().astype(np.float32)
            classes = pcd.point['class_id'].numpy().astype(np.int32).reshape(-1)
            distance_mask = points_3d[classes == int(i),1]
            distance = np.min(distance_mask)

            pcd = o3d.t.io.read_point_cloud(sorted_lidar_instance_list[number_frames_inst[-1]])
            points_3d = pcd.point['positions'].numpy().astype(np.float32)
            classes = pcd.point['class_id'].numpy().astype(np.int32).reshape(-1)
            distance_mask_h = points_3d[classes == int(i),1]
            distance_h = np.min(distance_mask_h)
            information_lidar['clip'][str(clip_name)].update({str(i): {'N_i': number_frames_inst[0], 'd_i': float(distance), 'N_f': number_frames_inst[-1], 'd_f': float(distance_h)}})


json_camera = json.dumps(information_camera, indent=4)
with open(os.path.join(str(clip_path_images),'camera_frame.json'), 'w') as  f:
    f.write(json_camera)

json_lidar = json.dumps(information_lidar, indent = 4)
with open(os.path.join(str(clip_path_lidar), 'lidar_frame.json'), 'w') as f:
    f.write(json_lidar)


    

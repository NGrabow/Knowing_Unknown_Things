import os
import cv2
import pickle
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import open3d.core as o3c
from pathlib import Path

from lidar_tracking_utils import segments_tracking_3d
'''
Code is adapted from https://github.com/kmaag/OOD-Tracking/
'''
def main():

 # ### Generate a binary heatmap before starting tracking calculation
    # method = 'max_logits'
    # base_path = r"/path/to/saved/lidar/prediction"
    # save_path = f"/path/to/saved/lidar/tracking_masks_{method}"
    # lidar_base_path = r"/path/to/lidar/data"
    # plot_path = os.path.join(save_path, "plots")
    # os.makedirs(plot_path, exist_ok=True)
    # threshold = None
    # min_t = np.inf
    # max_t = -np.inf

    # for folder_name in os.listdir(base_path):
    #     folder_path = os.path.join(base_path, folder_name)
    #     for file_name in os.listdir(folder_path):
    #         if method in file_name:


    #             if threshold is None:
    #                 data = np.loadtxt(os.path.join(folder_path, file_name))
    #                 if np.min(data) < min_t:
    #                     min_t = np.min(data)
    #                 if np.max(data) > max_t:
    #                     max_t = np.max(data)

    # threshold = (max_t-min_t)*0.5
    # print(f'threshold: {threshold}')
    # for folder_name in os.listdir(base_path):

    #     folder_path = os.path.join(base_path, folder_name)
    #     lidar_path = os.path.join(lidar_base_path, folder_name)
    #     os.makedirs(os.path.join(save_path, folder_name), exist_ok=True)
    #     for file_name in os.listdir(folder_path):
    #         if method in file_name:
    #             data = np.loadtxt(os.path.join(folder_path, file_name))
    #             data_thresholded = (data >= threshold).astype(np.uint8)
    #             data_lidar = os.path.join(lidar_path,'lidar_instances',f'lidar_cls_{file_name.split("_")[-1].split(".")[0]}.ply')
    #             pcd = o3d.t.io.read_point_cloud(data_lidar)
    #             thres = data_thresholded.reshape(-1,1)
    #             pcd.point['class_id'] = o3c.Tensor(thres, dtype= o3c.Dtype.Int32)
    #             os.makedirs(os.path.join(save_path, folder_name), exist_ok=True)
    #             o3d.t.io.write_point_cloud(os.path.join(save_path,folder_name,f'{method}_{file_name.split("_")[-1].split(".")[0]}.ply' ), pcd)


# ### tracking
    method = 'entropy'
    base_path = f"/path/to/saved/lidar/tracking_masks_{method}"
    save_path =r"/path/to/saved/lidar/tracking"

    for folder_name in os.listdir(base_path):
        segments_tracking_3d(base_path, folder_name, save_path, True)
    print(method)

if __name__ == "__main__":
    main()
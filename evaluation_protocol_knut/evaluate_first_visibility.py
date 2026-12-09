import numpy as np
from pathlib import Path
import os
import open3d as o3d
import open3d.core as o3c
import cv2
import json
from typing import Any, List#, Literal
from pathlib import Path
from PIL import Image as PIL_Image
import numpy as np
from matplotlib import pyplot
from easydict import EasyDict
from tqdm import tqdm
from scipy.special import softmax, expit
from joblib import Parallel, delayed
import latextable
import texttable
def compute_iou(gt,pred):
    '''
    gt and pred are binary masks
    '''
    gt_mask = np.where(gt.flatten()==255)
    pred_mask = np.where(pred.flatten()==255)
    u = len(np.unique(np.concatenate((gt_mask, pred_mask), axis = 1)))
    i = len(list(set(list(gt_mask[0]))&set(list(pred_mask[0]))))
    return i/u


def compute_first_frame(instances_gt=list, pred_mask = list, information = dict):
    '''
    Computing the relative frame number when an object is detected for the first time.
    Get tracking masks, compare it to the instance, compute the IoU  and if IoU>0.5 the object is detected for the first time 
    and the fv can be computed. If the object is never detected fv = -1. This results in a fv mean which can be negative. The result is also splitted in the object sizes huge, middle, small. 
    '''
    instance_list = []

    #val
    huge = 1024
    small = 145
    h, w = np.shape(instances_gt[0])
    for k, instance_frame in enumerate(instances_gt):
        instance = instance_frame
        ins = np.unique(instance)
        for i in ins: 
            if i != 0:
                if i not in instance_list and i != 0:
                    instance_list.append(i)
    instance_information_list = []
    for inst in instance_list:
        N_0_i = information[str(inst)]['N_i']
        N_f_i = information[str(inst)]['N_f']
        size = []
        fv=None
        mask_array = np.zeros(np.shape(instances_gt))

        for m in range(np.shape(mask_array)[0]):
            mask_array[m][instances_gt[m] == inst] = 255
            size.append(np.sum(mask_array[m][instances_gt[m]==inst]==255))
        median_size = np.median(size)
        if median_size <= small:
            s = 'small'
        elif median_size > huge:
            s = 'huge'
        else:
            s = 'middle'

        for i, p in enumerate(pred_mask):
            pred_id = np.unique(p)
            mask_inst = mask_array[i]
            if np.max(mask_inst) == 0:
                continue
            for id in pred_id:
                if id == 0:
                    continue
                mask_p = np.zeros(np.shape(p))
                mask_p[p == id] = 255
                iou = compute_iou(mask_inst, mask_p)
                if iou > 0.5:
                    fv = 1-((i-N_0_i)/(N_f_i-N_0_i))
                    break
            if fv is not None:
                break
        if fv is None:
            fv = -1
            found_frame = -1

        instance_information_list.append(({'instance': inst,'fv': fv, 'size': median_size}))
    return instance_information_list, instance_list

def compute_first_frame_lidar(instances_gt=list, pred_mask = list, information = dict):
    '''
    Computing the relative frame number when an object is detected for the first time.
    Get tracking masks, compare it to the instance, compute the IoU  and if IoU>0.5 the object is detected for the first time 
    and the fv can be computed. If the object is never detected fv = -1. This results in a fv mean which can be negative. The result is also splitted in the object sizes huge, middle, small. 
    '''
    instance_list = []

    # val
    huge = 64
    small = 20

    for k, instance_frame in enumerate(instances_gt):
        instance = instance_frame.point['class_id'].cpu().numpy().reshape(-1)
        ins = np.unique(instance)
        for i in ins: 
            if i != 0:
                if i not in instance_list and i != 0:
                    instance_list.append(i)
    instance_information_list = []
    for inst in instance_list:
        N_0_i = information[str(inst)]['N_i']
        N_f_i = information[str(inst)]['N_f']
        size = []
        fv=None

        id_instances_gt = instances_gt.copy()
        for m in range(len(id_instances_gt)):
            positions = id_instances_gt[m].point['positions'].cpu().numpy()
            class_id = id_instances_gt[m].point['class_id'].cpu().numpy().reshape(-1)
            size.append(np.sum(class_id==inst))
        median_size = np.median(size)
        if median_size <= small:
            s = 'small'
        elif median_size > huge:
            s = 'huge'
        else:
            s = 'middle'
        p_instances_gt = instances_gt.copy()
        for i, p in enumerate(pred_mask):
            pred_id = np.unique(p)
            mask_inst = np.zeros(np.shape(p_instances_gt[i].point['class_id'].reshape(-1).cpu().numpy()))
            mask_inst[p_instances_gt[i].point['class_id'].reshape(-1).cpu().numpy() == inst]=255
            if np.max(mask_inst) == 0:
                continue
            for id in pred_id:
                if id == 0:
                    continue
                mask_p = np.zeros(np.shape(p))
                mask_p[p == id] = 255
                iou = compute_iou(mask_inst, mask_p)
                if iou > 0.5:
                    fv = 1-((i-N_0_i)/(N_f_i-N_0_i))
                    break
            if fv is not None:
                break
        if fv is None:
            fv = -1

        instance_information_list.append(({'instance': inst,'fv': fv, 'size': median_size}))
    return instance_information_list





def compute_highes_distance(instances_gt=list,pred_mask = list, information= dict, threshold=np.float32):
    instance_list = []

    # val
    huge = 12.66527
    small = 8.262917
    for k, instance_frame in enumerate(instances_gt):
        instance = instance_frame.point['class_id'].cpu().numpy().reshape(-1)
        ins = np.unique(instance)
        for i in ins: 
            if i != 0:
                if i not in instance_list and i != 0:
                    instance_list.append(i)
    instance_information_list = []
    for inst in instance_list:
        D_0_i = information[str(inst)]['d_i']
        D_f_i = information[str(inst)]['d_f']
        if D_0_i < D_f_i:
            D_f_I = D_f_i
            D_f_i = D_0_i
            D_0_i = D_f_I
        distance = []
        hd=None
        dist = None
        d_instances_gt = instances_gt.copy()
        for m in range(len(d_instances_gt)):
            positions = d_instances_gt[m].point['positions'].cpu().numpy()
            class_id = d_instances_gt[m].point['class_id'].cpu().numpy().reshape(-1)
            if inst in class_id:
                distance.append(np.min(positions[class_id==inst,1]))
        median_distance = np.nanmedian(distance)
        if median_distance <= small:
            s = 'small'
        elif median_distance > huge:
            s = 'huge'
        else:
            s = 'middle'
        comp_instances_gt = instances_gt.copy()
        for i, p in enumerate(pred_mask):
            pred_id = np.unique(p)
            mask_inst = np.zeros(np.shape(comp_instances_gt[i].point['class_id'].reshape(-1).cpu().numpy()))
            mask_inst[comp_instances_gt[i].point['class_id'].reshape(-1).cpu().numpy() == inst]=255
            if np.max(mask_inst) == 0:
                continue
            for id in pred_id:
                if id == 0:
                    continue
                mask_p = np.zeros(np.shape(p))
                mask_p[p == id] = 255
                iou = compute_iou(mask_inst, mask_p)
                if iou > 0.5:
                    positions = comp_instances_gt[i].point['positions'].cpu().numpy()
                    gt_mask_d = np.where(mask_inst.flatten()==255)
                    pred_mask_d = np.where(mask_p.flatten() == 255)
                    intersection = list(set(list(gt_mask_d[0]))&set(list(pred_mask_d[0])))
                    d = np.median(positions[intersection,1])
                    if dist is None:
                        dist =d
                    elif dist < d:
                        dist = d

        if dist is not None:
            hd =((dist-D_f_i)/(D_0_i-D_f_i))

        if hd is None:
            hd = -1

        instance_information_list.append(({'instance': inst,'hd': hd, 'distance': median_distance}))
    return instance_information_list


def merge_results_lidar(results_fv, results_hd):

    #val
    huge = 64
    small = 20
    # val
    huge_hd = 12.66527
    small_hd = 8.262917
    huge_list = []
    middle_list = []
    small_list = []
    huge_list_distance = []
    middle_list_distance = []
    small_list_distance =  []
    for seq in results_fv.keys():
        for i, instance in enumerate(results_fv[seq]):
            if instance['size'] > huge:
                huge_list.append(instance['fv'])
            elif instance['size'] < small:
                small_list.append(instance['fv'])
            else:
                middle_list.append(instance['fv'])

    fv = huge_list.copy()
    fv.extend(small_list)
    fv.extend(middle_list)
    for seq in results_hd.keys():
        for i, instance in enumerate(results_hd[seq]):
            if instance['distance'] > huge_hd:
                huge_list_distance.append(instance['hd'])
            elif instance['distance'] < small_hd:
                small_list_distance.append(instance['hd'])
            else:
                middle_list_distance.append(instance['hd'])
    hd = huge_list_distance.copy()
    hd.extend(small_list_distance)
    hd.extend(middle_list_distance)

    return EasyDict(
        fv_mean = np.mean(fv),
        fv_std = np.std(fv),
        fv_small = np.mean(small_list),
        fv_small_std = np.std(small_list),
        fv_huge = np.mean(huge_list),
        fv_huge_std = np.std(huge_list),
        fv_middle = np.mean(middle_list),
        fv_middle_std = np.std(middle_list),
        hd_mean = np.mean(hd),
        hd_std = np.std(hd),
        hd_small = np.mean(small_list_distance),
        hd_small_std = np.std(small_list_distance),
        hd_huge = np.mean(huge_list_distance),
        hd_huge_std = np.std(huge_list_distance),
        hd_middle = np.mean(middle_list_distance),
        hd_middle_std = np.std(middle_list_distance)
    )
def merge_results(results):

    #val
    huge = 1024
    small = 145
    huge_list = []
    middle_list = []
    small_list = []
    for seq in results.keys():
        for i,instance in enumerate(results[seq]):
            if instance['size'] > huge:
                huge_list.append(instance['fv'])
            elif instance['size']<small:
                small_list.append(instance['fv'])
            else:
                middle_list.append(instance['fv'])
    fv = huge_list.copy()
    fv.extend(small_list)
    fv.extend(middle_list)

    return EasyDict(
        fv_mean = np.mean(fv),
        fv_std = np.std(fv),
        fv_small = np.mean(small_list),
        fv_small_std = np.std(small_list),
        fv_huge = np.mean(huge_list),
        fv_huge_std = np.std(huge_list),
        fv_middle = np.mean(middle_list),
        fv_middle_std = np.std(middle_list)
    )


if __name__ == "__main__":
    lidar_path = Path('path/to/lidar/data')
    gt_path = Path('path/to/lidar/data')
    method = 'yourmethod'
    instance_prediction_path = Path('path/to/lidar/tracking/method')
    dir_list = [dir for dir in lidar_path.iterdir() if dir.is_dir()]
    with open(str(lidar_path/'lidar_frame.json')) as json_data:
        lidar_information = json.load(json_data)
    first_view_results = {}
    highest_distance_results = {}
    for clip in sorted(dir_list):
        if 'clip' in str(clip).split('/')[-1]:
            lidar_info_clip = lidar_information['clip'][str(clip).split("/")[-1]]
            instances_information = []
            instances_path = clip/'lidar_instances'
            predictions_masks = sorted(list(instance_prediction_path.glob(os.path.join(f'{str(clip).split("/")[-1]}', f'{method}_*.npy'))))
            pr_masks = [np.load(p) for p in predictions_masks]
            for file in sorted(instances_path.glob('*.ply')):
                instances_information.append(o3d.t.io.read_point_cloud(file))
            first_view_results_clip = compute_first_frame_lidar(instances_information.copy(), pr_masks.copy(), lidar_info_clip.copy())
            highes_distance_clip = compute_highes_distance(instances_information.copy(), pr_masks.copy(), lidar_info_clip.copy())
            first_view_results.update({str(clip).split('/')[-1]:first_view_results_clip})
            highest_distance_results.update({str(clip).split('/')[-1]: highes_distance_clip})

    time_metrics = merge_results_lidar(first_view_results, highest_distance_results)

    table = texttable.Texttable()
    table.set_precision(3)
    table.set_max_width(600)
    table.set_cols_align(["c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c"])
    table.add_rows([["NAME", "mFV", "stdFV", "hFV", "stdhFV", "miFV", "stdmiFV", "sFV", "stdmsFV", "mHD", "stdHD", "hHD", "stdhHD", "miHD", "stdmiHD", "sHD", "stdsHD"],
                    [str(method), time_metrics["fv_mean"], time_metrics["fv_std"], time_metrics["fv_huge"], time_metrics["fv_huge_std"],  time_metrics["fv_middle"], time_metrics["fv_middle_std"], time_metrics["fv_small"],
                    time_metrics["fv_small_std"], time_metrics["hd_mean"], time_metrics["hd_std"], time_metrics["hd_huge"], time_metrics["hd_huge_std"], time_metrics["hd_middle"], time_metrics["hd_middle_std"], time_metrics["hd_small"],
                    time_metrics["hd_small_std"]]])
    print(table.draw())
    with open(os.path.join(lidar_path, f"ood_time_metrics_{method}.txt"), 'w+') as file:
        file.write(table.draw())
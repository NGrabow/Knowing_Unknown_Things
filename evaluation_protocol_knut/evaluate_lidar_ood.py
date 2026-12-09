import numpy as np
from pathlib import Path
import os
import open3d as o3d
import cv2
import json
from typing import Any, List
from PIL import Image as PIL_Image
from matplotlib import pyplot
from easydict import EasyDict
from tqdm import tqdm
from scipy.special import softmax, expit
from joblib import Parallel, delayed
from scipy.ndimage.measurements import label
from scipy import ndimage
import latextable
import texttable
from tqdm.contrib import tzip
from sklearn.cluster import DBSCAN

'''
The sIoU part is partially based on
https://github.com/vojirt/benchmark_issu/tree/main/benchmark/metrics
'''
SIZE_RANGES = {
    "all": (0, np.inf),
}

DISTANCE_RANGES = {
    "all": (0, np.inf),
}
SIZE_CATEGORIES = ["all"]
DISTANCE_CATEGORIES = ["all"]
CLASS_ID_SIZE_DISTANCE = 35

def get_size_category(num_class35_points):
    """
    Determine the size category based on the total number
    of class-35 points in one frame.
    """
    for category in SIZE_CATEGORIES:
        if category == "all":
            continue
        lower, upper = SIZE_RANGES[category]
        if lower <= num_class35_points < upper:
            return category

    return None


def get_distance_category(distance):
    """
    Determine the distance category based on the minimum
    distance of all class-35 points in one frame.
    """
    if distance is None:
        return None

    for category in DISTANCE_CATEGORIES:
        if category == "all":
            continue
        lower, upper = DISTANCE_RANGES[category]
        if lower <= distance < upper:
            return category

    return None


def get_frame_size_and_distance(points_3d, instances,class_id=CLASS_ID_SIZE_DISTANCE):
    """
    Calculate the two frame-level properties used for
    stratification.

    Size:
        Number of points with class_id == 35.

    Distance:
        Minimum value of coordinate index 1 among
        class-35 points.

    Returns
    -------
    num_class35_points : int
    min_distance : float or None
    """
    class35_mask = instances == class_id
    num_class35_points = int(np.sum(class35_mask))
    if num_class35_points == 0:
        return num_class35_points, None
    class35_points = points_3d[class35_mask.reshape(-1)]
    # Second coordinate = index 1
    min_distance = float(np.min(class35_points[:, 1]))
    return num_class35_points, min_distance


def frame_belongs_to_categories(num_class35_points, min_distance, size_category, distance_category):
    """
    Check whether a frame belongs to the requested
    size-distance combination.

    'all' means that this dimension is not filtered.
    """

    if size_category != "all":
        actual_size_category = get_size_category(num_class35_points)
        if actual_size_category != size_category:
            return False

    if distance_category != "all":
        actual_distance_category = get_distance_category( min_distance)

        if actual_distance_category != distance_category:
            return False

    return True

def compute_nr_instances(instances_list):
    number_i = []
    for inst in instances_list:
        instances = np.unique(inst[:, -1])
        for i in instances:
            if i not in number_i:
                number_i.append(i)

    return number_i


def compute_mask_gt(nr_i, inst):
    '''
    Ground truth masks are computed for the instances
    '''
    mask_orig = np.zeros((np.shape(inst[:, 0])[0], 1))
    mask_orig[inst[:, -1] > 0] = 1
    mask = mask_orig
    mask3d = inst
    mask3d_true = inst[:, -1] > 0
    mask3d = mask3d[mask3d_true == True]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(mask3d[:, 0:3])
    mask3d = pcd
    mask_gt = np.zeros(np.shape(inst))
    mask_gt[inst > 0] = 1

    return mask, mask3d, mask_gt


def compute_binary(pred, inst):
    '''
    Masks for prediction and a threshold is computed.
    '''
    vmin = np.min(pred)
    vmax = np.max(pred)
    v_05 = (vmax + vmin) * 0.5
    pred_bin = np.zeros((np.shape(pred)[0], 1))
    pred_bin[pred > v_05] = 1
    pred3d = inst
    pred3d_true = (pred_bin[:, 0] > 0)
    pred3d = pred3d[pred3d_true == True]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pred3d[:, 0:3])
    pred3d = pcd

    return pred_bin, pred3d, v_05


def compute_numpy_voxel_grid(voxel):
    '''
    Transform voxels to numpy grids
    '''
    voxels = voxel.get_voxels()
    indices = np.array([v.grid_index for v in voxels])
    indices -= indices.min(axis=0)
    shape = indices.max(axis=0) + 1
    grid = np.zeros(shape, dtype=np.uint8)
    for v in voxels:
        if v.color[0] > 0:
            index = v.grid_index
            grid[index[0], index[1], index[2]] = 1
    return grid


def get_foreground_points(points, class_id):
    """
    Keep only points where class_id > 0.
    """
    foreground_mask = class_id > 0
    foreground_points = points[foreground_mask]
    return foreground_points,foreground_mask


def segment_foreground(foreground_points,cluster_eps, min_points):
    """
    Segment foreground points into 3D connected components.

    DBSCAN is used because the point cloud is sparse.

    Returns
    -------
    labels : (N,) int32

        0 = noise
        1...N = component IDs
    """

    n_points = len(foreground_points)
    if n_points == 0:
        return np.empty(0, dtype=np.int32)

    if n_points < min_points:
        return np.zeros(n_points, dtype=np.int32)

    db = DBSCAN(eps=cluster_eps, min_samples=min_points, n_jobs=-1)
    db_labels = db.fit_predict(foreground_points)
    labels = np.zeros(n_points, dtype=np.int32)
    valid_labels = np.unique(db_labels[db_labels >= 0] )
    for new_id, old_id in enumerate(valid_labels, start=1):
        labels[db_labels == old_id] = new_id

    return labels


def compute_siou_instancer( mask_gt, pred, thr_seg, thr_inst, inst, mask3d, pred3d, v05):
    '''
    Compute instance wise anomaly masks
    '''

    #### DBSCAN
    anomaly_gt, anomaly_gt_mask = get_foreground_points(inst[:, 0:3], inst[:, -1])
    anomaly_pred, anomaly_pred_mask = get_foreground_points(inst[:, 0:3], pred[:, -1])
    anomaly_inst = segment_foreground(anomaly_gt, cluster_eps=0.5,min_points=3)
    anomaly_seg_p = segment_foreground(anomaly_pred, cluster_eps=0.5, min_points=3 )
    n_anomaly = len(np.unique(anomaly_inst))
    n_seg_pred = len(np.unique(anomaly_seg_p))
    anomaly_instances = np.zeros(len(inst), dtype=np.int32)
    anomaly_seg_pred = np.zeros(len(inst), dtype=np.int32)
    anomaly_instances[anomaly_gt_mask] = anomaly_inst
    anomaly_seg_pred[anomaly_pred_mask] = anomaly_seg_p

    if thr_seg is not None:
        labeled_mask = np.copy( anomaly_seg_pred)
        for comp in range(n_seg_pred + 1):
            area = len(anomaly_seg_pred[labeled_mask == comp])
            if area < thr_seg:
                anomaly_seg_pred[labeled_mask == comp] = 0

    labeled_mask = np.copy(anomaly_instances)
    label_pixel_gt = (inst[:, -1].copy())
    for comp in range(n_anomaly + 1):
        area = len(anomaly_instances[labeled_mask == comp])

        if area < thr_inst:
            label_pixel_gt[labeled_mask == comp] = 255
    mask_roi = (label_pixel_gt < 255)
    segmentation_filtered = np.copy(anomaly_seg_pred)
    segmentation_filtered[ anomaly_seg_pred > 0] = 1
    segmentation_filtered[label_pixel_gt == 255] = 0

    return (anomaly_instances[mask_roi], anomaly_seg_pred[mask_roi], segmentation_filtered)


def compute_siou(anomaly_instances,anomaly_seg_pred, iou_thresholds=np.linspace(0.25, 0.75, 11,endpoint=True),  tp_pp=0,recall=0):
    """
    Function that computes the segments metrics
    based on the adjusted IoU.
    """
    sIoU_gt = []
    size_gt = []

    for i in np.unique(anomaly_instances[anomaly_instances > 0]):
        tp_loc = anomaly_seg_pred[anomaly_instances == i]
        seg_ind = np.unique(tp_loc[tp_loc != 0])
        intersection = len(tp_loc[np.isin(tp_loc, seg_ind )])
        adjustment = len(anomaly_seg_pred[np.logical_and(~np.isin(anomaly_instances, [0, i]), np.isin(anomaly_seg_pred, seg_ind))])

        adjusted_union = (np.sum(np.isin(anomaly_seg_pred, seg_ind))
            + np.sum( anomaly_instances == i) - intersection - adjustment)
        sIoU_gt.append(intersection / adjusted_union)
        size_gt.append(np.sum(anomaly_instances == i))
    sIoU_pred = []
    size_pred = []
    prec_pred = []

    for i in np.unique(anomaly_seg_pred[anomaly_seg_pred > 0]):
        tp_loc = anomaly_instances[anomaly_seg_pred == i]
        seg_ind = np.unique(tp_loc[tp_loc != 0] )
        intersection = len(tp_loc[np.isin(tp_loc, seg_ind)])
        adjustment = len(anomaly_instances[np.logical_and( ~np.isin(anomaly_seg_pred, [0, i]), np.isin(anomaly_instances, seg_ind)) ])
        adjusted_union = (np.sum(np.isin(anomaly_instances, seg_ind)) + np.sum(anomaly_seg_pred == i)- intersection - adjustment)
        sIoU_pred.append(intersection / adjusted_union)
        size_pred.append(np.sum(anomaly_seg_pred == i ))
        prec_pred.append(intersection / np.sum(anomaly_seg_pred == i))
    sIoU_gt = np.array(sIoU_gt)
    sIoU_pred = np.array(sIoU_pred)
    size_gt = np.array(size_gt)
    size_pred = np.array(size_pred)
    prec_pred = np.array(prec_pred)

    results = EasyDict(
        sIoU_gt=sIoU_gt,
        sIoU_pred=sIoU_pred,
        size_gt=size_gt,
        size_pred=size_pred,
        prec_pred=prec_pred,
        tp_pp=tp_pp,
        recall=recall
    )

    for t in iou_thresholds:
        results["tp_" + str(int(t * 100))] = np.count_nonzero(sIoU_gt >= t)
        results["fn_" + str(int(t * 100))] = np.count_nonzero(sIoU_gt < t)

    return results

def aggregate_instance_metrics(frame_results: list):
    if len(frame_results) == 0:
        return {
            "tp_mean": 0,
            "fn_mean": 0,
            "tp_pp_mean": 0,
            "recall_mean": 0,
            "sIoU_gt_mean": 0,
            "sIoU_pred_mean": 0,
            "prec_pred": 0
        }

    total_gt_instances = sum(len(r.sIoU_gt) for r in frame_results)
    if total_gt_instances > 0:
        sIoU_gt_mean = sum(np.sum(r.sIoU_gt) for r in frame_results) / total_gt_instances
    else:
        sIoU_gt_mean = 0

    total_pred_instances = sum(len(r.sIoU_pred) for r in frame_results)
    if total_pred_instances > 0:
        sIoU_pred_mean = sum(np.sum(r.sIoU_pred) for r in frame_results) / total_pred_instances

    else:
        sIoU_pred_mean = 0

    total_prec_instances = sum(len(r.prec_pred) for r in frame_results)
    if total_prec_instances > 0:
        prec_pred_mean = sum(np.sum(r.prec_pred) for r in frame_results) / total_prec_instances

    else:
        prec_pred_mean = 0

    tp_pp_values = [float(np.asarray(r.tp_pp).squeeze()) for r in frame_results]
    if len(tp_pp_values) > 0:
        tp_pp_mean = np.mean(tp_pp_values )

    else:
        tp_pp_mean = 0

    recall_values = [float(np.asarray( r.recall).squeeze()) for r in frame_results]
    if len(recall_values) > 0:
        recall_mean = np.mean(recall_values)

    else:
        recall_mean = 0

    return {
        "tp_mean": 0,
        "fn_mean": 0,
        "tp_pp_mean": tp_pp_mean,
        "recall_mean": recall_mean,
        "sIoU_gt_mean": sIoU_gt_mean,
        "sIoU_pred_mean": sIoU_pred_mean,
        "prec_pred": prec_pred_mean
    }

def compute_metrics(nr_i,instances,pred,thresh_seg_size,thresh_inst_size):
    '''
    Compute the original frame-level metrics.

    The actual TP / Recall / sIoU calculation is unchanged.
    '''
    result_list_frame = []
    for pre, inst in tzip(pred, instances):
        masks_gt, mask3d, mask = compute_mask_gt(nr_i, inst)
        pred_bin, pred3d, v05 = compute_binary(pre,inst)
        tp = np.zeros((np.shape(inst)[0], 1))
        tp[(masks_gt == 1) & (masks_gt == pred_bin)] = 1
        if sum(tp) >= thresh_seg_size:
            tp_pp = sum(tp) / sum(pred_bin)
            recall = sum(tp) / sum(masks_gt)
            anomaly_gt, anomaly_pred, msk = (
                compute_siou_instancer(
                    mask,
                    pred_bin,
                    thresh_seg_size,
                    thresh_inst_size,
                    inst,
                    mask3d,
                    pred3d,
                    v05
                )
            )
            results = compute_siou(anomaly_gt, anomaly_pred,np.linspace(0.25, 0.75, 11,endpoint=True), tp_pp, recall)
            result_list_frame.append( results)
    return result_list_frame

def compute_3d_ood_detection_category(pred,sequences, data_base_path, model_name, size_category,distance_category):
    '''
    Evaluate one Size x Distance category.

    Size:
        total number of class-35 points in the frame.

    Distance:
        minimum value of coordinate index 1 among
        all class-35 points in the frame.
    '''

    thresh_segsize = 3
    thresh_inst_size = 3
    result_list_frame = []
    for seq in sequences:
        gt_path = []
        pred_path = []
        path = Path(data_base_path) / seq / 'lidar_classes'
        pred_p = Path(pred) / "prediction" / seq

        for root, dirs, files in os.walk(path):
            for file in files:
                gt_file = os.path.join(path,file)
                pred_file = os.path.join(pred_p, f"{model_name}_{file.split('.')[0]}.txt")
                gt_path.append(gt_file)
                pred_path.append(pred_file)
        gt_instance_list = []
        pred_instance_list = []
        for file_gt, file_pred in zip(gt_path, pred_path):
            pcd = o3d.t.io.read_point_cloud(file_gt)
            points_3d = pcd.point['positions'].numpy().astype(np.float32)
            instances = pcd.point['class_id'].numpy().astype(np.int32)
            num_class35_points, min_distance = (get_frame_size_and_distance(points_3d, instances, class_id=CLASS_ID_SIZE_DISTANCE))
            if not frame_belongs_to_categories(num_class35_points, min_distance, size_category, distance_category):
                continue

            gt_instance = np.concatenate((points_3d, instances), axis=1)
            pred_instance = np.loadtxt(file_pred)
            gt_instance_list.append(gt_instance)
            pred_instance_list.append(pred_instance)

        if len(gt_instance_list) == 0:
            continue
        nr_instances = len(compute_nr_instances(gt_instance_list))
        results_seq = compute_metrics(
            nr_instances,
            gt_instance_list,
            pred_instance_list,
            thresh_segsize,
            thresh_inst_size
        )
        result_list_frame.extend(results_seq)
    final_results = (aggregate_instance_metrics(result_list_frame))
    return final_results

def compute_3d_ood_detection(pred, sequences, data_base_path, model_name):
    all_results = {}
    for size_category in SIZE_CATEGORIES:
        for distance_category in DISTANCE_CATEGORIES:
            print('\n------------------------------------------')
            print(f'Evaluating Size={size_category}, Distance={distance_category}')
            print('------------------------------------------')
            results = (
                compute_3d_ood_detection_category(
                    pred=pred,
                    sequences=sequences,
                    data_base_path=data_base_path,
                    model_name=model_name,
                    size_category=size_category,
                    distance_category=distance_category
                )
            )
            all_results[(size_category, distance_category)] = results

    return all_results

def get_detection_results(all_results, output_path, model_name):
    print('\n======================================================')
    print('OOD METRICS BY SIZE AND MINIMUM DISTANCE')
    print('======================================================')
    for size_category in SIZE_CATEGORIES:
        for distance_category in DISTANCE_CATEGORIES:
            results = all_results[(size_category, distance_category)]
            print('\n------------------------------------------')
            print(f'Size = {size_category},Distance = {distance_category}')
            print(f'TP/PP: {results["tp_pp_mean"]}')
            print(f'Recall: {results["recall_mean"]}')
            print(f'sIoU: {results["sIoU_gt_mean"]}')
            print(f'sIoU pred: {results["sIoU_pred_mean"]}')
            print(f'prec_pred: {results["prec_pred"]}')

    table = texttable.Texttable()
    table.set_precision(4)
    table.set_cols_align(["c","c","c","c","c","c"])
    table.add_rows([["SIZE", "DIST", "TP/PP", "Recall", "sIoU","sIoU pred"],
        *[[size_category,distance_category, all_results[(size_category, distance_category)]["tp_pp_mean"],
                all_results[(size_category, distance_category)]["recall_mean"], all_results[(size_category, distance_category)]["sIoU_gt_mean"],
                all_results[ (size_category, distance_category)]["sIoU_pred_mean"]] for size_category in SIZE_CATEGORIES for distance_category in DISTANCE_CATEGORIES]
    ])
    print('\nOOD-detection by size and distance')
    print(table.draw())
    latex_table = latextable.draw_latex(table,caption=("OOD detection by size and minimum distance of class 35"),
        label="table:ood_detection_size_distance")
    print(latex_table)
    output_file = (f'{output_path}/{model_name}_3d_detection_size_distance.txt')
    with open(output_file,'w') as file:
        file.write(table.draw())
        file.write('\n\nLaTeX:\n')
        file.write(latex_table)


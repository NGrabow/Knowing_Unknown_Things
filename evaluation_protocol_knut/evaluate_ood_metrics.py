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
from scipy.ndimage.measurements import label
'''
This code is based mainly on https://github.com/vojirt/benchmark_issu/tree/main/benchmark/metrics
'''
def segment_metrics(anomaly_instances,anomaly_seg_pred,iou_thresholds=np.linspace(0.25, 0.75, 11, endpoint=True), size=None):
    if size is None:

        size_classes = {
            "all": None
        }

    else:

        assert len(size) == 4,  "size either None or [a, b, c, 'all']."

        a, b, c, all_label = size

        assert all_label == "all", "Fourth element has to be all"

        assert a <= b <= c,  "a<b<c"

        size_classes = {
            "small": (0, a),
            "medium": (a, b),
            "large": (b, c),
            "all": None
        }

    sIoU_gt = []
    size_gt = []
    for i in np.unique(anomaly_instances[anomaly_instances > 0]):
        tp_loc = anomaly_seg_pred[anomaly_instances == i]
        seg_ind = np.unique(tp_loc[tp_loc != 0])
        intersection = len(tp_loc[np.isin(tp_loc, seg_ind)])
        adjustment = len(anomaly_seg_pred[np.logical_and(~np.isin(anomaly_instances, [0, i]), np.isin(anomaly_seg_pred, seg_ind))])
        adjusted_union = (np.sum(np.isin(anomaly_seg_pred, seg_ind))+ np.sum(anomaly_instances == i)- intersection- adjustment)
        sIoU_gt.append(intersection / adjusted_union)
        size_gt.append(np.sum(anomaly_instances == i))

    sIoU_pred = []
    size_pred = []
    prec_pred = []

    for i in np.unique(anomaly_seg_pred[anomaly_seg_pred > 0]):
        tp_loc = anomaly_instances[anomaly_seg_pred == i]
        seg_ind = np.unique(tp_loc[tp_loc != 0])
        intersection = len(tp_loc[np.isin(tp_loc, seg_ind)])
        adjustment = len(anomaly_instances[ np.logical_and( ~np.isin(anomaly_seg_pred, [0, i]), np.isin(anomaly_instances, seg_ind))])
        adjusted_union = (np.sum(np.isin(anomaly_instances, seg_ind))+ np.sum(anomaly_seg_pred == i)- intersection- adjustment)
        sIoU_pred.append(intersection / adjusted_union)
        size_pred.append(np.sum(anomaly_seg_pred == i))
        prec_pred.append(intersection / np.sum(anomaly_seg_pred == i))

    sIoU_gt = np.array(sIoU_gt)
    sIoU_pred = np.array(sIoU_pred)
    size_gt = np.array(size_gt)
    size_pred = np.array(size_pred)
    prec_pred = np.array(prec_pred)
    results = {}

    for class_name, size_range in size_classes.items():
        if size_range is None:
            gt_mask = np.ones(len(size_gt), dtype=bool)
        else:
            min_size, max_size = size_range
            gt_mask = ((size_gt >= min_size) & (size_gt < max_size))

        if size_range is None:
            pred_mask = np.ones(len(size_pred), dtype=bool)

        else:
            min_size, max_size = size_range
            pred_mask = ((size_pred >= min_size) & (size_pred < max_size))
        class_result = EasyDict(
            sIoU_gt=sIoU_gt[gt_mask],
            sIoU_pred=sIoU_pred[pred_mask],
            size_gt=size_gt[gt_mask],
            size_pred=size_pred[pred_mask],
            prec_pred=prec_pred[pred_mask]
        )
        for t in iou_thresholds:
            threshold_name = str(int(t * 100))
            class_result["tp_" + threshold_name] = (np.count_nonzero(sIoU_gt[gt_mask] >= t))
            class_result["fn_" + threshold_name] = (np.count_nonzero(sIoU_gt[gt_mask] < t))
            class_result["fp_" + threshold_name] = (np.count_nonzero(prec_pred[pred_mask] < t))

        results[class_name] = class_result

    return results

def default_instancer(anomaly_p: np.ndarray, label_pixel_gt: np.ndarray, thresh_p: float,
                      thresh_segsize, thresh_instsize):

    if isinstance(thresh_segsize, list):
        thresh_segsize_low = thresh_segsize[0]
        thresh_segsize_high = thresh_segsize[1]
    else:
        thresh_segsize_low = thresh_segsize
        thresh_segsize_high = 1e12

    if isinstance(thresh_instsize, list):
        thresh_instsize_low = thresh_instsize[0]
        thresh_instsize_high = thresh_instsize[1]
    else:
        thresh_instsize_low = thresh_instsize
        thresh_instsize_high = 1e12

    """segmentation from pixel-wise anoamly scores"""
    segmentation = np.copy(anomaly_p)
    segmentation[anomaly_p > thresh_p] = 1
    segmentation[anomaly_p <= thresh_p] = 0

    anomaly_gt = np.zeros(label_pixel_gt.shape)
    anomaly_gt[label_pixel_gt == 1] = 1
    anomaly_pred = np.zeros(label_pixel_gt.shape)
    anomaly_pred[segmentation == 1] = 1
    anomaly_pred[label_pixel_gt == 255] = 0

    """connected components"""
    structure = np.ones((3, 3), dtype=np.uint8)
    anomaly_instances, n_anomaly = label(anomaly_gt, structure)
    anomaly_seg_pred, n_seg_pred = label(anomaly_pred, structure)

    """remove connected components below size threshold"""
    if thresh_segsize is not None:
        labeled_mask = np.copy(anomaly_seg_pred)
        for comp in range(n_seg_pred+1):
            area = len(anomaly_seg_pred[labeled_mask == comp]) 
            if area < thresh_segsize_low or area >= thresh_segsize_high:
                anomaly_seg_pred[labeled_mask == comp] = 0

    labeled_mask = np.copy(anomaly_instances)
    label_pixel_gt = label_pixel_gt.copy() # copy for editing
    for comp in range(n_anomaly + 1):
        area = len(anomaly_instances[labeled_mask == comp])
        if area < thresh_instsize_low or area >= thresh_instsize_high: 
            label_pixel_gt[labeled_mask == comp] = 255

    """restrict to region of interest"""
    mask_roi = label_pixel_gt < 255
    segmentation_filtered = np.copy(anomaly_seg_pred).astype("uint8")
    segmentation_filtered[anomaly_seg_pred>0] = 1
    segmentation_filtered[label_pixel_gt==255] = 0

    return anomaly_instances[mask_roi], anomaly_seg_pred[mask_roi], segmentation_filtered

def process_frame_instances(
        label_pixel_gt: np.ndarray,
        anomaly_p: np.ndarray,
        ood_tracking,
        fid: str = None,
        dset_name: str = None,
        method_name: str = None,
        visualize: bool = True,
        size=None,
        **_):

    if size is None:
        size_classes = ["all"]
    else:
        size_classes = ["small", "medium", "large", "all"]

    results = {}
    for class_name in size_classes:
        if size is None:
            thresh_p = ood_tracking.best_f1_threshold
        else:
            thresh_p = ood_tracking[class_name].best_f1_threshold
        anomaly_gt, anomaly_pred, mask = default_instancer(
            anomaly_p,
            label_pixel_gt,
            thresh_p,
            7 * 7,
            7 * 7
        )

        metric_results = segment_metrics(
            anomaly_gt,
            anomaly_pred,
            np.linspace(
                0.25,
                0.75,
                11,
                endpoint=True
            ),
            size=size
        )

        results[class_name] = metric_results[class_name]
    if size is None:
        return results["all"]

    return results

def binary_confusion_matrix(
        prob : np.ndarray, gt_label_bool : np.ndarray, 
        num_bins : int = 1024, bin_strategy = 'percentiles', 
        normalize : bool = False, dtype = np.float64):
    
    area = gt_label_bool.__len__()

    gt_area_true = np.count_nonzero(gt_label_bool)
    gt_area_false = area - gt_area_true

    prob_at_true = prob[gt_label_bool]
    prob_at_false = prob[~gt_label_bool]

    if bin_strategy == 'uniform':
        # bins spread uniforms in 0 .. 1
        bins = num_bins
        histogram_range = [-0.01, 1.01]
    elif bin_strategy == 'percentiles':
        # dynamic bins representing the range of occurring values
        # bin edges are following the distribution of positive and negative pixels
        # choose thresholds to surround the range of values
        vmin = np.min(prob)
        vmax = np.max(prob)
        vrange = vmax-vmin
        eps = np.maximum(vrange*1e-2, 1e-2) # make sure there is some separation between the thresholds
        bins = [ [vmin - eps, vmax + eps] ]

        if prob_at_true.size:
            bins += [ np.quantile(prob_at_true, np.linspace(0, 1, min(num_bins//2, prob_at_true.size))) ]
        if prob_at_false.size:
            bins += [ np.quantile(prob_at_false, np.linspace(0, 1, min(num_bins//2, prob_at_false.size))) ]

        bins = np.concatenate(bins)
        # sort and remove duplicates, duplicated cause an exception in np.histogram
        bins = np.unique(bins)
        histogram_range = None

    # the area of positive pixels is divided into
    #   - true positives - above threshold
    #   - false negatives - below threshold
    tp_rel, _ = np.histogram(prob_at_true, bins=bins, range=histogram_range)
    # the curve goes from higher thresholds to lower thresholds
    tp_rel = tp_rel[::-1]
    # cumsum to get number of tp at given threshold
    tp = np.cumsum(tp_rel)
    # GT-positives which are not TP are instead FN
    fn = gt_area_true - tp

    # the area of negative pixels is divided into
    #   - false positives - above threshold
    #   - true negatives - below threshold
    fp_rel, bin_edges = np.histogram(prob_at_false, bins=bins, range=histogram_range)
    # NOTE: the bin_edges from the histogram fnc are rounded or not full precision for case where the range is specified, 
    # internally I hope it uses the uclipped values. The histogram_bin_edges fnc return unclipped 
    # values (this is clear when you increase number of bins). Not sure if related to any specific version of numpy.
    bin_edges = np.histogram_bin_edges([0, 1], bins=bins, range=histogram_range)

    # the curve goes from higher thresholds to lower thresholds
    bin_edges = bin_edges[::-1]
    fp_rel = fp_rel[::-1]
    # cumsum to get number of fp at given threshold
    fp = np.cumsum(fp_rel)
    # GT-negatives which are not FP are instead TN
    tn = gt_area_false - fp

    cmat_sum = np.array([
        [tp, fp],
        [fn, tn],
    ]).transpose(2, 0, 1).astype(dtype)

    if normalize:
        cmat_sum *= (1./area)

    return EasyDict(
        bin_edges = bin_edges,
        cmat_sum = cmat_sum,
        tp_rel = tp_rel,
        fp_rel = fp_rel,
        num_pos = gt_area_true,
        num_neg = gt_area_false,
    )


#@staticmethod
def aggregate_dynamic_bins(frame_results):
    thresholds = np.concatenate([r.bin_edges[1:] for r in frame_results])

    tp_relative = np.concatenate([r.tp_rel for r in frame_results], axis=0)
    fp_relative = np.concatenate([r.fp_rel for r in frame_results], axis=0)

    num_positives = sum(r.num_pos for r in frame_results)
    num_negatives = sum(r.num_neg for r in frame_results)


    threshold_order = np.argsort(thresholds)[::-1]

    # We start at threshold = 1, and lower it
    # Initially, prediction=0, all GT=1 pixels are false-negatives, and all GT=0 pixels are true-negatives.

    tp_cumu = np.cumsum(tp_relative[threshold_order].astype(np.float64))
    fp_cumu = np.cumsum(fp_relative[threshold_order].astype(np.float64))

    cmats = np.array([
        # tp, fp
        [tp_cumu, fp_cumu],
        # fn, tn
        [num_positives - tp_cumu, num_negatives - fp_cumu],
    ]).transpose([2, 0, 1])

    return EasyDict(
        cmat = cmats,
        thresholds = thresholds[threshold_order],
    )

def aggregate_instance_metrics(frame_results, size=None):

    if size is None:
        class_names = ["all"]
        class_results = {
            "all": frame_results
        }

    else:
        class_names = ["small", "medium", "large", "all"]

        class_results = {
            class_name: [frame_result[class_name] for frame_result in frame_results] for class_name in class_names
        }

    aggregated = {}

    thresholds = np.linspace(
        0.25,
        0.75,
        11,
        endpoint=True
    )

    for class_name in class_names:

        results = class_results[class_name]

        if len(results) == 0:
            continue
        num_gt = sum(len(r.sIoU_gt) for r in results)
        num_pred = sum(len(r.sIoU_pred) for r in results)
        if num_gt > 0:
            sIoU_gt_mean = (sum(np.sum(r.sIoU_gt) for r in results)/ num_gt)
        else:
            sIoU_gt_mean = 0.0
        if num_pred > 0:
            sIoU_pred_mean = (sum(np.sum(r.sIoU_pred) for r in results) / num_pred)
            prec_pred_mean = (sum(np.sum(r.prec_pred) for r in results) / num_pred)
        else:
            sIoU_pred_mean = 0.0
            prec_pred_mean = 0.0

        ag_results = {
            "tp_mean": 0.,
            "fn_mean": 0.,
            "fp_mean": 0.,
            "f1_mean": 0.,

            "sIoU_gt": sIoU_gt_mean,
            "sIoU_pred": sIoU_pred_mean,
            "prec_pred": prec_pred_mean,
        }

        for t in thresholds:
            key = str(int(t * 100))
            tp = sum(r["tp_" + key] for r in results            )
            fn = sum(r["fn_" + key] for r in results)
            fp = sum(r["fp_" + key] for r in results)
            denominator = 2 * tp + fn + fp

            if denominator > 0:
                f1 = (2 * tp) / denominator
            else:
                f1 = 0.0

            if np.isclose(t, 0.25) or \
               np.isclose(t, 0.50) or \
               np.isclose(t, 0.75):

                ag_results["tp_" + key] = tp
                ag_results["fn_" + key] = fn
                ag_results["fp_" + key] = fp
                ag_results["f1_" + key] = f1

            ag_results["tp_mean"] += tp
            ag_results["fn_mean"] += fn
            ag_results["fp_mean"] += fp
            ag_results["f1_mean"] += f1

        num_thresholds = len(thresholds)

        ag_results["tp_mean"] /= num_thresholds
        ag_results["fn_mean"] /= num_thresholds
        ag_results["fp_mean"] /= num_thresholds
        ag_results["f1_mean"] /= num_thresholds

        aggregated[class_name] = EasyDict(ag_results)

    if size is None:
        return aggregated["all"]

    return aggregated

def aggregate(frame_results, size=None):

    if size is None:
        if len(frame_results) == 0:
            return None

        if isinstance(frame_results[0], dict):
            class_names = ["all"]
            class_results = {
                "all": [r["all"] for r in frame_results]
            }
        else:
            class_names = ["all"]
            class_results = {
                "all": frame_results
            }

    else:
        class_names = ["small", "medium", "large", "all"]

        class_results = {
            class_name: [frame_result[class_name] for frame_result in frame_results] for class_name in class_names
            }

    aggregated = {}

    for class_name in class_names:
        results_class = class_results[class_name]
        ag = aggregate_dynamic_bins(results_class)
        thresholds = ag.thresholds
        cmats = ag.cmat
        curves = curves_from_cmats(
            cmats,
            thresholds
        )
        aggregated[class_name] = curves

    if size is None:
        return aggregated["all"]

    return aggregated


def curves_from_cmats(cmats, thresholds, debug_thresholds=False):
    # The threshold goes from high to low
    # The thresholds are independent for each frame which can result in repeated thresholds.
    # Here we collapse those segments of the curve that would be caused by repeated thresholds.
    # We choose the indices where each threshold appears for the last time.
    # This means that all the samples for this threshold have been accounted for. 
    # Thanks to Jan Ackermann from ETHZ for reporting problems with the AP curves.

    thr_unique_indices = np.nonzero(thresholds[:-1] != thresholds[1:])[0]
    if thr_unique_indices[0] != 0 and thresholds[thr_unique_indices[0]] != thresholds[0]:
        thr_unique_indices = np.concatenate([[0], thr_unique_indices])  
    if thr_unique_indices[-1] != cmats.__len__()-1 and thresholds[thr_unique_indices[-1] ] != thresholds[cmats.__len__()-1]:
        thr_unique_indices = np.concatenate([thr_unique_indices, [cmats.__len__()-1]])

    # Ignore the entries for repeated thresholds.
    cmats = cmats[thr_unique_indices]
    thresholds = thresholds[thr_unique_indices]

    assert np.all(thresholds[:-1] != thresholds[1:]), f"CURVES_FROM_CMATS: Same threshold values detected! {thresholds}"

    tp = cmats[:, 0, 0]
    fp = cmats[:, 0, 1]
    fn = cmats[:, 1, 0]
    tn = cmats[:, 1, 1]

    num_pos = tp[0] + fn[0]
    num_neg = fp[0] + tn[0]

    # Ensure the end points of the curve, PR curve starts at precision = 1, recall = 0
    if tp[0] != 0 or fp[0] != 0:
        tp = np.concatenate([[0], tp])
        fp = np.concatenate([[0], fp])
        fn = np.concatenate([[num_pos], fn])
        tn = np.concatenate([[num_neg], tn])
        thresholds = np.concatenate([[float(np.max(thresholds)) + 1], thresholds])

    if tp[-1] != num_pos or fp[-1] != num_neg:
        tp = np.concatenate([tp, [num_pos]])
        fp = np.concatenate([fp, [num_neg]])
        fn = np.concatenate([fn, [0]])
        tn = np.concatenate([tn, [0]])
        thresholds = np.concatenate([thresholds, [float(np.max(thresholds)) - 1]])

    num_steps = tp.shape[0]

    tp_rates = tp / (tp+fn)
    fp_rates = fp / (fp+tn)

    # At a particularly high threshold (at the beginning of the confusion matrix collection)
    # there may not yet be any predictions (tp+fp == 0).
    # Calculating precision in that range would result in a division by zero,
    # we set the precision in that range to 1 to follow how the curve should start.

    n_preds = tp+fp
    precisions = np.ones(num_steps, np.float64)
    precisions[n_preds > 0] = tp[n_preds > 0] / n_preds[n_preds > 0]

    recalls = tp / (tp+fn)

    f1_scores = (2 * tp) / (2 * tp + fp + fn)

    tpr95_index = np.searchsorted(tp_rates, 0.95)
    if tpr95_index < tp_rates.shape[0]:
        fpr_tpr95 = fp_rates[tpr95_index]
        tpr95_threshold = float(thresholds[tpr95_index])
    else:
        # tpr95 was not reached
        fpr_tpr95 = 1.0
        tpr95_threshold = 0.0

    fpr5_index = np.searchsorted(fp_rates, 0.05)
    if fpr5_index < fp_rates.shape[0]:
        tpr_fpr5 = tp_rates[fpr5_index]
        fpr5_threshold = float(thresholds[fpr5_index])
    else:
        assert False, "This should never be reached"

    recall50_index = np.searchsorted(recalls, 0.50)
    recall50_threshold = float(thresholds[recall50_index])

    ix = np.nanargmax(f1_scores)

    if debug_thresholds:
        print('f1_scores', 'len', len(f1_scores), f1_scores)
        print('thresholds', 'len', len(thresholds), thresholds)

        from matplotlib import pyplot
        fig, plot = pyplot.subplots(1, 1)
        plot.plot(f1_scores, label='f1 scores')
        plot.plot(thresholds, label='thresholds')
        fig.legend()
        fig.savefig('debug_best_threshold.png')

    best_f1_threshold = float(thresholds[ix])
    best_f1 = f1_scores[ix]

    # Change the sum strategy to match sklearn rather than 
    # taking the triangular area under the rising curve.
    ap = np.sum(np.diff(recalls) * precisions[1:])

    return EasyDict(
        curve_tpr = tp_rates,
        curve_fpr = fp_rates,
        curve_precision = precisions,
        curve_recall = recalls,
        
        thresholds = thresholds,

        # areas
        area_ROC = np.trapz(tp_rates, fp_rates),
        area_PRC = ap,

        tpr95_fpr = fpr_tpr95,
        tpr95_threshold = tpr95_threshold,
        fpr5_tpr = tpr_fpr5, 
        fpr5_threshold = fpr5_threshold,

        recall50_threshold = recall50_threshold,
        best_f1_threshold = best_f1_threshold,
        best_f1 = best_f1
    )

def mask_from_label_range(labels, id_or_range):
    if isinstance(id_or_range, (tuple, list)) and id_or_range.__len__() == 2:
        range_low, range_high = id_or_range
        return (range_low <= labels) & (labels <= range_high)
    else:
        return labels == id_or_range
    
def frames_result_comp(pred_path, gt_path, size=None):
    pred = np.load(pred_path)
    gt = np.asarray(PIL_Image.open(gt_path))
    h, w = gt.shape[:2]
    if size is None:
        size_classes = ["all"]
        size_bounds = {}
    else:
        assert len(size) >= 3,  "size "
        a = size[0]
        b = size[1]
        c = size[2]
        size_classes = ["small", "medium", "large", "all"]
        size_bounds = {
            "small":   (0, a),
            "medium":  (a, b),
            "large":   (b, c),
        }
    anomaly_mask = (gt == 35)
    structure = np.ones((3, 3), dtype=np.uint8)
    gt_instances, n_instances = label(anomaly_mask.astype(np.uint8), structure)
    instance_sizes = np.bincount(gt_instances.ravel())
    valid_roi = np.isin(gt, np.arange(0, 34)) | (gt == 35)
    frames_results = {}
    for class_name in size_classes:

        label_class = np.zeros((h, w), dtype=np.uint8)
        label_class[gt == 35] = 0
        if class_name == "all":
            label_class[gt == 35] = 1
        else:
            low, high = size_bounds[class_name]
            for instance_id in range(1, n_instances + 1):
                area = instance_sizes[instance_id]
                if low <= area < high:
                    label_class[gt_instances == instance_id] = 1

        label_class[~valid_roi] = 255
        mask_roi = label_class < 255
        labels_in_roi = label_class[mask_roi]
        predictions_in_roi = pred[mask_roi]
        frames_results[class_name] = binary_confusion_matrix(
            predictions_in_roi,
            labels_in_roi.astype(bool)
        )
    label_bin = np.zeros((h, w), dtype=np.uint8)
    label_bin[gt == 35] = 1

    return frames_results, label_bin, pred
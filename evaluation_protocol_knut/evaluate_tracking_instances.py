import os
import time
import pickle
import concurrent.futures
import numpy as np
from PIL import Image
from pathlib import Path
import cv2
'''
This code is based mainly on https://github.com/kmaag/Obstacle-Sequence-Challenge

'''
def comp_remaining_metrics(tracking_metrics):
    """
    helper function for metrics calculation
    """

    tracking_metrics["mot_a"] = 1 - (
        (
            tracking_metrics["fn"]
            + tracking_metrics["fp"]
            + tracking_metrics["switch_id"]
        )
        / (tracking_metrics["tp"] + tracking_metrics["fn"])
    )

    tracking_metrics["mismatches"] = tracking_metrics["switch_id"] / (
        tracking_metrics["tp"] + tracking_metrics["fn"]
    )

    tracking_metrics["precision"] = tracking_metrics["tp"] / (
        tracking_metrics["tp"] + tracking_metrics["fp"]
    )

    tracking_metrics["recall"] = tracking_metrics["tp"] / (
        tracking_metrics["tp"] + tracking_metrics["fn"]
    )

    tracking_metrics["mot_p"] = tracking_metrics["center_dist"] / tracking_metrics["tp"]

    return tracking_metrics


def merge_results(io_root, sequences, result_list, size=None):
    if size is None:
        size_classes = ["all"]
    else:
        assert len(size) == 4, "size muss entweder None oder [a, b, c, 'all'] sein."
        a, b, c, all_label = size
        assert all_label == "all", "Das vierte Element von size muss 'all' sein."
        assert a <= b <= c, "Die Größenlimits müssen aufsteigend sein."
        size_classes = ["small","medium", "large", "all"]

    def create_empty_result():
        return {
            "num_frames": np.zeros((1)),
            "gt_objects": np.zeros((7, 2)),
            "tp": np.zeros((1)),
            "fp": np.zeros((1)),
            "fn": np.zeros((1)),
            "precision": np.zeros((1)),
            "recall": np.zeros((1)),
            "matching": {},
            "tracking_length": np.zeros((2)),
            "mot_a": np.zeros((1)),
            "switch_id": np.zeros((1)),
            "mismatches": np.zeros((1)),
            "mot_p": np.zeros((1)),
            "center_dist": np.zeros((1)),
            "GT": np.zeros((1)),
            "mostly_tracked": np.zeros((1)),
            "partially_tracked": np.zeros((1)),
            "mostly_lost": np.zeros((1)),
        }
    tracking_metrics = {class_name: create_empty_result() for class_name in size_classes}
    for results in result_list:
        sequence_results = results

        for class_name in size_classes:
            if class_name not in sequence_results:
                continue
            result = sequence_results[class_name]
            for metric in tracking_metrics[class_name]:
                if metric in [
                    "num_frames",
                    "gt_objects",
                    "tp",
                    "fp",
                    "fn",
                    "tracking_length",
                    "switch_id",
                    "center_dist",
                    "GT",
                    "mostly_tracked",
                    "partially_tracked",
                    "mostly_lost",
                ]:
                    tracking_metrics[class_name][metric] += (result[metric])
    tracking_results = {}

    for class_name in size_classes:
        tracking_results[class_name] = comp_remaining_metrics(tracking_metrics[class_name])
    return tracking_results





def eval_tracking_seq(seq, io_root, basenames, img_paths, size=None):
    start = time.time()
    gt_max = 7
    if size is None:
        size_classes = {"all": None}
    else:
        assert len(size) == 4, \
            "size has to be either [a,b,c,all] or all."
        a, b, c, all_label = size
        assert all_label == "all", \
            "The fourth element has to be all"
        assert a <= b <= c, \
            "a<b<c"
        size_classes = {
            "small":  (0, a),
            "medium": (a, b),
            "large":  (b, c),
            "all":    None
        }

    all_results = {}

    for class_name in size_classes:
        all_results[class_name] = {
            "num_frames": np.zeros((1)),
            "gt_objects": np.zeros((gt_max, 2)),
            "tp": np.zeros((1)),
            "fp": np.zeros((1)),
            "fn": np.zeros((1)),
            "precision": np.zeros((1)),
            "recall": np.zeros((1)),
            "matching": {},
            "tracking_length": np.zeros((2)),
            "mot_a": np.zeros((1)),
            "switch_id": np.zeros((1)),
            "mismatches": np.zeros((1)),
            "mot_p": np.zeros((1)),
            "center_dist": np.zeros((1)),
            "GT": np.zeros((1)),
            "mostly_tracked": np.zeros((1)),
            "partially_tracked": np.zeros((1)),
            "mostly_lost": np.zeros((1)),
        }

    instances_prediction = sorted(list(Path(basenames).glob(f'{str(seq).split("/")[-1]}/*.npy')))

    if len(instances_prediction) == 0:
        return None

    target_paths = sorted(list(io_root.glob(f'{str(seq).split("/")[-1]}/instances/*.png')))
    num_imgs = len(target_paths)
    idx = 0
    matching = {}

    for class_name in size_classes:
        matching[class_name] = {}
        for j in range(gt_max):
            matching[class_name]["lengths_" + str(j)] = []
            matching[class_name]["ids_" + str(j)] = []

    tp_tmp = {class_name: np.zeros(gt_max) for class_name in size_classes}
    for n in range(num_imgs):

        l_n = n + idx

        for class_name in size_classes:
            all_results[class_name]["num_frames"] += 1

        components = np.load(instances_prediction[l_n])

        if target_paths[l_n] != None:

            gt = np.array(cv2.imread(target_paths[l_n],cv2.IMREAD_GRAYSCALE))
            gt_unique = np.unique(gt)
            gt_sizes = np.zeros(gt_max)

            for j in range(gt_max):
                gt_sizes[j] = np.sum(gt == (j + 1))
            for class_name, size_range in size_classes.items():
                for j in range(gt_max):
                    area = gt_sizes[j]
                    if area <= 0:
                        continue
                    if size_range is not None:
                        min_size, max_size = size_range
                        if not (min_size <= area < max_size):
                            continue

                    all_results[class_name]["gt_objects"][j, 0] += 1
                    all_results[class_name]["gt_objects"][j, 1] += 1

                all_results[class_name]["GT"] = max(all_results[class_name]["GT"], len(gt_unique) - 1)
            comp_unique = np.unique(components)

            for class_name, size_range in size_classes.items():
                all_results[class_name]["fp"] += len(comp_unique) - 1
                iou_id = np.ones((gt_max, 2)) * -1
                comp_ids = comp_unique[1:]
                if len(comp_ids) > 0:
                    num_comp = len(comp_ids)
                    valid = ((gt >= 1) & (gt <= gt_max) & (components != 0))
                    gt_valid = gt[valid]
                    comp_valid = components[valid]
                    comp_idx = np.searchsorted(comp_ids, comp_valid)
                    encoded = ((gt_valid.astype(np.int64) - 1) * num_comp + comp_idx)
                    intersection = np.bincount( encoded, minlength=gt_max * num_comp).reshape(gt_max, num_comp)
                    gt_counts = np.bincount(gt[(gt >= 1) & (gt <= gt_max)].astype(np.int64) - 1, minlength=gt_max)
                    comp_counts = np.bincount(np.searchsorted(comp_ids, components[components != 0]),minlength=num_comp)
                    union = (gt_counts[:, None] + comp_counts[None, :] - intersection)
                    valid_union = union > 0
                    iou_matrix = np.zeros_like(union, dtype=np.float64)
                    iou_matrix[valid_union] = (intersection[valid_union] / union[valid_union])
                    best_idx = np.argmax(iou_matrix, axis=1)
                    best_iou = np.max(iou_matrix, axis=1)
                    for j in range(gt_max):
                        area = gt_sizes[j]
                        if area <= 0:
                            continue
                        if size_range is not None:
                            min_size, max_size = size_range

                            if not (min_size <= area < max_size):
                                continue

                        if best_iou[j] > 0:
                            iou_id[j, 0] = best_iou[j]
                            iou_id[j, 1] = (comp_ids[best_idx[j]])
                match_ids = np.unique(iou_id[:, 1])
                if len(match_ids) > 0 and match_ids[0] == -1:
                    match_ids = match_ids[1:]
                all_results[class_name]["fp"] -= len(match_ids)

                for j in range(gt_max):
                    area = gt_sizes[j]
                    if area <= 0:
                        continue
                    if size_range is not None:
                        min_size, max_size = size_range
                        if not (min_size <= area < max_size):
                            continue

                    if iou_id[j, 0] > 0:
                        tp_tmp[class_name][j] += 1
                        pred_id = iou_id[j, 1]
                        x_y_component = np.sum(np.asarray(np.where(components == pred_id)),axis=1)
                        x_y_gt = np.sum(np.asarray(np.where(gt == (j + 1))), axis=1)
                        all_results[class_name]["center_dist"] += ((x_y_component[1]/ np.sum(components == pred_id)-x_y_gt[1]/ np.sum(gt == (j + 1))) ** 2
                            + (x_y_component[0] / np.sum(components == pred_id) -x_y_gt[0] / np.sum(gt == (j + 1))) ** 2) ** 0.5
                    elif j + 1 in gt_unique:
                        all_results[class_name]["fn"] += 1

                    if (( len(matching[class_name]["ids_" + str(j)]) == 0 and iou_id[j, 0] > 0) or
                        (len(matching[class_name]["ids_" + str(j)]) != 0 and iou_id[j, 0] > 0 and iou_id[j, 1]!= matching[class_name]["ids_" + str(j)][-1])):

                        matching[class_name]["ids_" + str(j)].append(iou_id[j, 1])
                        matching[class_name]["lengths_" + str(j)].append(0)
                    if (len(matching[class_name]["ids_" + str(j)]) != 0 and iou_id[j, 1] == matching[class_name]["ids_" + str(j)][-1]):
                        matching[class_name]["lengths_" + str(j)][-1] += 1

        else:
            for class_name in size_classes:
                for j in range(gt_max):
                    if (all_results[class_name]["gt_objects"][j, 0] > 0):
                        all_results[class_name]["gt_objects"][j, 0] += 1

                    if (len(matching[class_name]["ids_" + str(j)]) != 0 and np.sum(components == matching[class_name]["ids_" + str(j)][-1]) > 0):
                        matching[class_name]["lengths_" + str(j)][-1] += 1

    final_results = {}
    for class_name in size_classes:
        results = all_results[class_name]

        for j in range(gt_max):

            if len(matching[class_name][ "ids_" + str(j)]) > 0:
                results["switch_id"] += (len(matching[class_name]["ids_" + str(j)]) - 1)

        for j in range(gt_max):
            results["tracking_length"][0] += np.sum(matching[class_name]["lengths_" + str(j)])
        results["tracking_length"][1] = np.sum(results["gt_objects"][:, 0])
        results["tp"] += np.sum(tp_tmp[class_name])

        for j in range(gt_max):
            if results["gt_objects"][j, 1] > 0:

                quotient = (tp_tmp[class_name][j] / results["gt_objects"][j, 1])
                if quotient >= 0.8:
                    results["mostly_tracked"] += 1
                elif quotient >= 0.2:
                    results["partially_tracked"] += 1
                else:
                    results["mostly_lost"] += 1
        results["matching"] = matching[class_name]
        results = comp_remaining_metrics(results)
        final_results[class_name] = results
        print(
            seq,
            class_name,
            "GT =", np.sum(
                results["gt_objects"][:, 1]
            ),
            "MT =", results["mostly_tracked"],
            "PT =", results["partially_tracked"],
            "ML =", results["mostly_lost"],
            "SUM =", (results["mostly_tracked"]  + results["partially_tracked"] + results["mostly_lost"]))

    return final_results



def evaluate_tracking(dataset,io_root,instance_prediction_path,num_cpus=1, size=None):
    result_list = []
    if num_cpus == 1:
        for k, seq in enumerate(dataset):
            r = eval_tracking_seq(seq, io_root, instance_prediction_path,  dataset, size=size )
            if r is not None:
                result_list.append(r)

    else:
        p_args = [(seq, io_root, instance_prediction_path, dataset, size) for seq in dataset]
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus) as executer:
            results = executer.map(eval_tracking_seq,*zip(*p_args))
            result_list = [r for r in results if r is not None]

    tracking_metrics = merge_results(io_root, dataset, result_list,size=size)

    return tracking_metrics
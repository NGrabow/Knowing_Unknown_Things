import os
import time
import concurrent.futures

import numpy as np
from pathlib import Path

import open3d as o3d
from tqdm import tqdm

import latextable
import texttable

SIZE_RANGES ={
    "all": (0, np.inf),
}


#val 

DISTANCE_RANGES = {
    "all": (0, np.inf),
}


SIZE_CATEGORIES = [ "all"]
DISTANCE_CATEGORIES = [ "all"]

def get_size_category(num_points):
    for category in ["small", "medium", "large"]:
        lower, upper = SIZE_RANGES[category]
        if lower <= num_points < upper:
            return category

    return None


def get_distance_category(distance):
    for category in ["small", "medium", "large"]:
        lower, upper = DISTANCE_RANGES[category]
        if lower <= distance < upper:
            return category
    return None

def object_belongs_to_category(num_points, distance,size_category,distance_category,):
    if size_category != "all":
        current_size = get_size_category(num_points)
        if current_size != size_category:
            return False

    if distance_category != "all":
        current_distance = get_distance_category(distance)
        if current_distance != distance_category:
            return False

    return True


def create_empty_results(gt_max=7):

    return {
        "num_frames": np.zeros((1)),
        "gt_objects": np.zeros((gt_max, 2)),
        "tp": np.zeros((1)),
        "fp": np.zeros((1)),
        "fn": np.zeros((1)),
        "precision": np.zeros((1)),
        "recall": np.zeros((1)),
        "matching": [],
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

def comp_remaining_metrics(tracking_metrics):
    denominator = (
        tracking_metrics["tp"]
        + tracking_metrics["fn"]
    )

    if denominator > 0:
        tracking_metrics["mismatches"] = (
            tracking_metrics["switch_id"]
            / denominator
        )
        tracking_metrics["recall"] = (
            tracking_metrics["tp"]
            / denominator
        )

    else:
        tracking_metrics["mismatches"] = 0
        tracking_metrics["recall"] = 0

    if tracking_metrics["tp"] > 0:
        tracking_metrics["mot_p"] = (
            tracking_metrics["center_dist"]
            / tracking_metrics["tp"]
        )
    else:
        tracking_metrics["mot_p"] = 0
    return tracking_metrics

def merge_results(result_list):
    tracking_metrics = create_empty_results()
    for results in result_list:
        for tm in tracking_metrics:
            if tm in [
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
                tracking_metrics[tm] += results[tm]

    return comp_remaining_metrics(tracking_metrics)

def eval_tracking_seq(seq,io_root,prediction_path,method,size_category, distance_category,):
    gt_max = 7
    results = create_empty_results(gt_max)
    instances_prediction = sorted(list(Path(prediction_path).glob(f'{str(seq).split("/")[-1]}/{method}*.npy')))
    if len(instances_prediction) == 0:
        return None
    target_paths = sorted(list(io_root.glob(f'{str(seq).split("/")[-1]}/lidar_instances/*.ply')))
    num_imgs = min(len(target_paths),len(instances_prediction))

    tracking_state = {}
    for j in range(gt_max):
        tracking_state[j] = {
            "last_pred_id": None,
            "has_prediction": False,
            "tp": 0,
            "gt": 0,
            "tracking_length": 0,
        }

    for n in tqdm(range(num_imgs),desc=(f"{seq} | size={size_category} | distance={distance_category}"),leave=False,):
        results["num_frames"] += 1
        components = np.load(instances_prediction[n])
        pcd = o3d.t.io.read_point_cloud(target_paths[n])
        gt = (pcd.point["class_id"].reshape(-1).cpu().numpy().astype(np.int32, copy=False))
        points = (pcd.point["positions"].cpu().numpy())
        gt_unique = np.unique(gt)
        comp_unique = np.unique( components)
        comp_ids = comp_unique[comp_unique != 0]
        iou_id = (np.ones((gt_max, 2)) * -1)
        if len(comp_ids) > 0:
            num_comp = len(comp_ids)
            valid = ((gt >= 1) & (gt <= gt_max)& (components != 0))
            gt_valid = gt[valid]
            comp_valid = components[valid]
            comp_idx = np.searchsorted(comp_ids, comp_valid)
            encoded = ((gt_valid.astype(np.int64) - 1) * num_comp+ comp_idx)
            intersection = np.bincount(encoded, minlength=gt_max * num_comp).reshape(gt_max, num_comp)
            gt_counts = np.bincount(gt[(gt >= 1) & (gt <= gt_max)].astype(np.int64) - 1, minlength=gt_max)
            comp_counts = np.bincount(np.searchsorted(comp_ids, components[components != 0]), minlength=num_comp)
            union = (gt_counts[:, None] + comp_counts[None, :] - intersection)
            valid_union = union > 0
            iou_matrix = np.zeros_like(union, dtype=np.float64)
            iou_matrix[valid_union] = (intersection[valid_union]/ union[valid_union])
            best_idx = np.argmax(iou_matrix,axis=1)
            best_iou = np.max(iou_matrix, axis=1)
            for j in range(gt_max):
                if best_iou[j] > 0:
                    iou_id[j, 0] = (best_iou[j])
                    iou_id[j, 1] = (comp_ids[best_idx[j]])

        for j in range(gt_max):
            gt_id = j + 1
            gt_mask = (gt == gt_id)
            if not np.any(gt_mask):
                continue
            num_gt_points = int(np.sum(gt_mask))
            gt_points = points[gt_mask]
            distance = float(np.min(gt_points[:, 1]))
            belongs = object_belongs_to_category(
                num_gt_points,
                distance,
                size_category,
                distance_category,
            )

            has_prediction = (iou_id[j, 0] > 0)
            current_pred_id = None
            if has_prediction:
                current_pred_id = (iou_id[j, 1])

            previous_pred_id = (tracking_state[j]["last_pred_id"])
            real_id_switch = False
            if has_prediction:
                if (tracking_state[j]["has_prediction"] and current_pred_id != previous_pred_id):
                    real_id_switch = True

                tracking_state[j]["last_pred_id"] = current_pred_id
                tracking_state[j]["has_prediction"] = True


            if not belongs:
                continue

            tracking_state[j]["gt"] += 1
            results["gt_objects"][j, 0] += 1
            results["gt_objects"][j, 1] += 1
            results["GT"] = max(results["GT"], np.sum([tracking_state[k]["gt"] > 0 for k in range(gt_max)]))
            if has_prediction:
                tracking_state[j]["tp"] += 1
                tracking_state[j]["tracking_length"] += 1
                results["tp"] += 1

                if real_id_switch:
                    results["switch_id"] += 1

                pred_mask = (components == current_pred_id)
                x_y_component = np.sum(np.asarray(np.where(pred_mask)), axis=1)
                x_y_gt = np.sum(np.asarray(np.where(gt_mask)), axis=1)
                pred_center_x = (x_y_component[0] /np.sum(pred_mask))
                gt_center_x = (x_y_gt[0] /np.sum(gt_mask))
                results["center_dist"] += (np.abs(pred_center_x - gt_center_x))

            else:
                results["fn"] += 1
    for j in range(gt_max):
        results["tracking_length"][0] += (tracking_state[j]["tracking_length"])
    results["tracking_length"][1] = np.sum(results["gt_objects"][:, 0])

    for j in range(gt_max):
        gt_count = tracking_state[j]["gt"]
        tp_count = tracking_state[j]["tp"]
        if gt_count > 0:
            quotient = (tp_count / gt_count)
            if quotient >= 0.8:
                results["mostly_tracked"] += 1

            elif quotient >= 0.2:
                results["partially_tracked"] += 1

            else:
                results["mostly_lost"] += 1

    results["matching"] = (tracking_state)
    return results

def evaluate_tracking(dataset, io_root,instance_prediction_path, method,size_category, distance_category, num_cpus=1,):

    result_list = []
    if num_cpus == 1:

        for seq in tqdm(dataset, desc=(f"size={size_category}, distance={distance_category}")):

            result = eval_tracking_seq(
                seq=seq,
                io_root=io_root,
                prediction_path=instance_prediction_path,
                method=method,
                size_category=size_category,
                distance_category=distance_category,
            )
            if result is not None:
                result_list.append(result)
    else:
        p_args = [(seq,io_root, instance_prediction_path, method, size_category,distance_category,) for seq in dataset]
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cpus) as executor:
            futures = [executor.submit(eval_tracking_seq,*args) for args in p_args]
            for future in futures:
                result = future.result()
                if result is not None:
                    result_list.append(result)

    if len(result_list) == 0:
        return None

    return merge_results(result_list)

def evaluate_all_conditions(dataset, io_root, instance_prediction_path, method, num_cpus=1,):
    all_results = {}
    for size_category in SIZE_CATEGORIES:
        for distance_category in DISTANCE_CATEGORIES:
            print()
            print("=" * 80)
            print(f"SIZE = {size_category} | DISTANCE = {distance_category}")
            print("=" * 80)
            metrics = evaluate_tracking(
                dataset=dataset,
                io_root=io_root,
                instance_prediction_path=instance_prediction_path,
                method=method,
                size_category=size_category,
                distance_category=distance_category,
                num_cpus=num_cpus,
            )
            if metrics is not None:
                all_results[(size_category, distance_category)] = metrics

    return all_results

def print_results(all_results,):
    print()
    print("================ TRACKING RESULTS ================")
    print()
    table = texttable.Texttable()
    table.set_precision(4)
    table.set_max_width(600)
    table.set_cols_align(["c", "c","c", "c", "c", "c","c",])
    rows = [["SIZE", "DIST", "MOTP", "MT", "PT", "ML","IDSW",]]
    for size_category in SIZE_CATEGORIES:
        for distance_category in DISTANCE_CATEGORIES:
            key = ( size_category, distance_category)
            if key not in all_results:
                continue
            metrics = all_results[key]
            rows.append([size_category, distance_category, float(metrics["mot_p"]), int(metrics["mostly_tracked"]), int(metrics["partially_tracked"]), int(metrics["mostly_lost"]), int(metrics["switch_id"]), ])
    table.add_rows(rows)
    print(table.draw())

def save_results(all_results, output_dir, method,):

    output_dir = Path(output_dir)
    output_dir.mkdir( parents=True, exist_ok=True)
    table = texttable.Texttable()
    table.set_precision(4)
    table.set_max_width(600)
    table.set_cols_align(["c","c","c", "c","c","c","c",])
    rows = [["SIZE","DIST","MOTP","MT","PT","ML","IDSW",]]
    for size_category in SIZE_CATEGORIES:
        for distance_category in DISTANCE_CATEGORIES:
            key = (size_category, distance_category)
            if key not in all_results:
                continue
            metrics = all_results[key]
            rows.append([size_category, distance_category,metrics["mot_p"], metrics["mostly_tracked"], metrics["partially_tracked"], metrics["mostly_lost"], metrics["switch_id"],])

    table.add_rows(rows)
    output_file = f"{output_dir}/{method}_ood_tracking_size_distance.txt"
    with open(output_file,"w+") as file:
        file.write(
            latextable.draw_latex(table,
                caption=("LiDAR tracking by object size and distance"),
                label=(f"table:lidar_tracking_{method}_size_distance"),
            )
        )

    print()
    print(f"Saved results to:\n{output_file}")




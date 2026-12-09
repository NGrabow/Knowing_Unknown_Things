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
import sys
import latextable
import texttable
import argparse
#sys.path.append(str(Path(__file__).parent.parent / "osc_main"))
from evaluate_tracking_instances import evaluate_tracking
from scipy.ndimage.measurements import label
from evaluate_first_visibility import compute_first_frame, compute_highes_distance, merge_results
from evaluate_ood_metrics import frames_result_comp, aggregate, process_frame_instances, aggregate_instance_metrics
from evaluate_semantic_segmentation import generate_matrix, evaluate_pair, get_iou_score_for_label, get_score_average
from collections import namedtuple
from paths import DATA_DIR, DATA_METHODS
'''
Pseudocode:
1. Load clips, predications,  load scores, json information per clip
2. MOTA, MOTP berechnen
3. first view, highest distance und most tacked implementieren

4. given: threshold, sizes and distances which classify it in different groups
'''

'''
Load clips, scores, json information and predictions (if possible)
Get threshold from computing it. We will use the tpr95 threshold
Compute the new metrices 
'''
class KnUT( ):
    KnUTClass = namedtuple('KnUTClass', ['name', 'id', 'train_id', 'category', 'category_id',
                                                     'has_instances', 'ignore_in_eval', 'color'])

    labels = [
        KnUTClass('unlabeled', 0, 255, 'void', 0, False, True, (0, 0, 0)),
        KnUTClass('ego vehicle', 1, 255, 'void', 0, False, True, (0, 0, 0)),
        KnUTClass('rectification border', 2, 255, 'void', 0, False, True, (0, 0, 0)),
        KnUTClass('out of roi', 3, 255, 'void', 0, False, True, (0, 0, 0)),
        KnUTClass('static', 4, 255, 'void', 0, False, True, (0, 0, 0)),
        KnUTClass('dynamic', 5, 255, 'void', 0, False, True, (111, 74, 0)),
        KnUTClass('ground', 6, 255, 'void', 0, False, True, (81, 0, 81)),
        KnUTClass('road', 7, 0, 'flat', 1, False, False, (128, 64, 128)),
        KnUTClass('sidewalk', 8, 1, 'flat', 1, False, False, (244, 35, 232)),
        KnUTClass('parking', 9, 255, 'flat', 1, False, True, (250, 170, 160)),
        KnUTClass('rail track', 10, 255, 'flat', 1, False, True, (230, 150, 140)),
        KnUTClass('building', 11, 2, 'construction', 2, False, False, (70, 70, 70)),
        KnUTClass('wall', 12, 3, 'construction', 2, False, False, (102, 102, 156)),
        KnUTClass('fence', 13, 4, 'construction', 2, False, False, (190, 153, 153)),
        KnUTClass('guard rail', 14, 255, 'construction', 2, False, True, (180, 165, 180)),
        KnUTClass('bridge', 15, 255, 'construction', 2, False, True, (150, 100, 100)),
        KnUTClass('tunnel', 16, 255, 'construction', 2, False, True, (150, 120, 90)),
        KnUTClass('pole', 17, 5, 'object', 3, False, False, (153, 153, 153)),
        KnUTClass('polegroup', 18, 255, 'object', 3, False, True, (153, 153, 153)),
        KnUTClass('traffic light', 19, 6, 'object', 3, False, False, (250, 170, 30)),
        KnUTClass('traffic sign', 20, 7, 'object', 3, False, False, (220, 220, 0)),
        KnUTClass('vegetation', 21, 8, 'nature', 4, False, False, (107, 142, 35)),
        KnUTClass('terrain', 22, 9, 'nature', 4, False, False, (152, 251, 152)),
        KnUTClass('sky', 23, 10, 'sky', 5, False, False, (70, 130, 180)),
        KnUTClass('person', 24, 11, 'human', 6, True, False, (220, 20, 60)),
        KnUTClass('rider', 25, 12, 'human', 6, True, False, (255, 0, 0)),
        KnUTClass('car', 26, 13, 'vehicle', 7, True, False, (0, 0, 142)),
        KnUTClass('truck', 27, 14, 'vehicle', 7, True, False, (0, 0, 70)),
        KnUTClass('bus', 28, 15, 'vehicle', 7, True, False, (0, 60, 100)),
        KnUTClass('caravan', 29, 255, 'vehicle', 7, True, True, (0, 0, 90)),
        KnUTClass('trailer', 30, 255, 'vehicle', 7, True, True, (0, 0, 110)),
        KnUTClass('train', 31, 16, 'vehicle', 7, True, False, (0, 80, 100)),
        KnUTClass('motorcycle', 32, 17, 'vehicle', 7, True, False, (0, 0, 230)),
        KnUTClass('bicycle', 33, 18, 'vehicle', 7, True, False, (119, 11, 32)),
        KnUTClass('license plate', -1, -1, 'vehicle', 7, False, True, (0, 0, 142)),
    ]

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.uint8)):  # Catch all numpy integers
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)
    
def processed_frames(image_path, gt_path, prediction_path, sensors = ['image'], size = None):
    if 'image' or 'both' in sensors:
        dir_list = [dir for dir in image_path.iterdir() if dir.is_dir()]
        with open(str(image_path/'camera_frame.json')) as json_data:
            camera_information  = json.load(json_data)

    first_view_results = {}
    tracked_clips = {}
    for clip in sorted(dir_list):
        if 'clip' in str(clip).split('/')[-1]:
            camera_info_clip = camera_information['clip'][str(clip).split('/')[-1]]
            instances_information = []
            instance_path = clip/'instances'
            predictions_mask = sorted(list(prediction_path.glob(f'{str(clip).split("/")[-1]}/*.npy')))
            pr_masks =[np.load(p) for p in predictions_mask]
            for file in sorted(instance_path.glob('*.png')):
                instances_information.append(cv2.imread(file, cv2.IMREAD_GRAYSCALE))
            first_view_results_clip, instance_list = compute_first_frame(instances_information, pr_masks, camera_info_clip)
            first_view_results.update({str(clip).split('/')[-1]: first_view_results_clip})
    print(f'size: {size}')
    tracking_metrics = evaluate_tracking(dir_list, image_path, prediction_path,size =  size)
    time_metrics = merge_results(first_view_results)
    json_fv = json.dumps(first_view_results, cls=NpEncoder, indent = 2)
    with open(os.path.join('fv_results_test.json'), 'w') as f:
        f.write(json_fv)
    return tracking_metrics, time_metrics
    



'''
For the fv and hd we need: instance wise softmax probability mit num_inst 
The input needs also containing: input image (hxw), ground truth (hxw), softmax probabilities (n_inst,) and score values (n_inst,) and score values (hxw) independent of instance
for each pixel for classical OOD computation
'''

'''
For Tracking we need: Prediction_path_scores [480,768] np.array, Instanzen Masken [len(clips), #instances max, 480, 768] np.array, Instances softmax [len(clips), #instces max] np.array
For Semantic Segmentation we need: Logits/Softmax [num classes, 480, 768] np.array
For OOD-detection we need: Prediction_path_scores [480, 768]  np.array
'''
parser = argparse.ArgumentParser()
parser.add_argument("--task", default = ['ood_detection', 'ood_tracking'], help='choose a task')
parser.add_argument("--prediction_path", required=True, help='where are the predictions')
parser.add_argument("--output_path", required=True, help="where should be the results saved")
parser.add_argument("--model_name", required=True, help="Name of model")

args = parser.parse_args()
task = args.task
prediction_path = args.prediction_path
output_path = args.output_path
model_name = args.model_name
data_dir = 'path/to/image_data_val'

image_path = data_dir
gt_path = data_dir
instance_prediction_path = f'{prediction_path}/tracking_{model_name}'
path = Path(data_dir)
prediction_path_det = Path(f'{prediction_path}/{model_name}')

size_tracking =  [145,1024,np.inf,"all"]#val
size_detection =[164, 1073, np.inf, "all"] #val
if size_tracking is not None:
    size_names = ["small", "medium", "large", "all"]

if 'ood_tracking' in task:
    tracking_metrics, time_metrics = processed_frames(Path(image_path), Path(gt_path), Path(instance_prediction_path), size = size_tracking)
frames_results = []
label_bin = []
pred_an = []

if 'ood_detection' in task:
    for root, dir, files in os.walk(prediction_path_det):
        for file in files:
            pred = os.path.join(root,file)
            gt_path = os.path.join(path, root.split('/')[-1], 'sam3_labels',file.split('.')[0]+'.png')
            frs, l, p = frames_result_comp(pred,gt_path, size = size_detection)
            frames_results.append(frs)
            label_bin.append(l)
            pred_an.append(p)
    ood_tracking = aggregate(frames_results, size = size_detection)

    frames_results_instance = []

    for la, pr in zip(label_bin, pred_an):
        frames_results_instance.append(process_frame_instances(la, pr, ood_tracking, size=size_detection))
    instance_ood = aggregate_instance_metrics(frames_results_instance, size=size_detection)



if 'ood_tracking' in task:
    if size_tracking is None:
        tracking_metrics = tracking_metrics["all"]

        print('---------------------------TRACKING RESULTS----------------------------------')
        print(f'MOTP: {tracking_metrics["mot_p"]}')
        print(f'MOTA: {tracking_metrics["mot_a"]}')
        print(f'MT  : {tracking_metrics["mostly_tracked"]}')
        print(f'PT  : {tracking_metrics["partially_tracked"]}')
        print(f'ML  : {tracking_metrics["mostly_lost"]}')
        print('\n')
        print('---------------------------TIME METRICS---------------------------------------')
        print(f'FVmean  : {time_metrics["fv_mean"]}')
        print(f'FVhuge  : {time_metrics["fv_huge"]}')
        print(f'FVmiddle: {time_metrics["fv_middle"]}')
        print(f'FVsmall : {time_metrics["fv_small"]}')
        print(f'STD of FV: {time_metrics["fv_std"]}')
        print(f'STD of FV huge: {time_metrics["fv_huge_std"]}')
        print(f'STD of FV middle: {time_metrics["fv_middle_std"]}')
        print(f'STD of FV small: {time_metrics["fv_small_std"]}')
        print('\n')
    else:
        for size in range(len(size_tracking)):
            metrics = tracking_metrics[size_names[size]]
            print('---------------------------TRACKING RESULTS----------------------------------')
            print(f'MOTP: {metrics["mot_p"]}')
            print(f'MOTA: {metrics["mot_a"]}')
            print(f'MT  : {metrics["mostly_tracked"]}')
            print(f'PT  : {metrics["partially_tracked"]}')
            print(f'ML  : {metrics["mostly_lost"]}')
            print('\n')
            print('---------------------------TIME METRICS---------------------------------------')
            print(f'FVmean  : {time_metrics["fv_mean"]}')
            print(f'FVhuge  : {time_metrics["fv_huge"]}')
            print(f'FVmiddle: {time_metrics["fv_middle"]}')
            print(f'FVsmall : {time_metrics["fv_small"]}')
            print(f'STD of FV: {time_metrics["fv_std"]}')
            print(f'STD of FV huge: {time_metrics["fv_huge_std"]}')
            print(f'STD of FV middle: {time_metrics["fv_middle_std"]}')
            print(f'STD of FV small: {time_metrics["fv_small_std"]}')
            print('\n')

if 'ood_detection' in task:
    if size_detection is None:
        ood_tracking = ood_tracking["all"]
        instance_ood = instance_ood["all"]
        print('---------------------------OOD METRICS----------------------------------------')
        print(f'FPR95: {ood_tracking["tpr95_fpr"]}')
        print(f'TPR5 : {ood_tracking["fpr5_tpr"]}')
        print(f'AP   : {ood_tracking["area_PRC"]}')
        print(f'mF1  : {instance_ood["f1_mean"]}')
        print(f'sIoU : {instance_ood["sIoU_gt"]}')
        print(f'PPV  : {instance_ood["prec_pred"]}')
        print(f'F1 Threshold: {ood_tracking["best_f1_threshold"]}')

    else: 
        for size in range(len(size_detection)):
            ood_metrics = ood_tracking[size_names[size]]
            instance_metrics = instance_ood[size_names[size]]
            print('---------------------------OOD METRICS----------------------------------------')
            print(f'FPR95: {ood_metrics["tpr95_fpr"]}')
            print(f'TPR5 : {ood_metrics["fpr5_tpr"]}')
            print(f'AP   : {ood_metrics["area_PRC"]}')
            print(f'mF1  : {instance_metrics["f1_mean"]}')
            print(f'sIoU : {instance_metrics["sIoU_gt"]}')
            print(f'PPV  : {instance_metrics["prec_pred"]}')
            print(f'F1 Threshold: {ood_metrics["best_f1_threshold"]}')

 
                    
if 'ood_tracking' in task:
    for size_name in size_names:
        # ood_track = ood_tracking[size_name]
        # instance_oo = instance_ood[size_name]
        tracking = tracking_metrics[size_name]
        table = texttable.Texttable()
        table.set_precision(4)
        table.set_max_width(600)
        table.set_cols_align([ "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c", "c"])
        table.add_rows([["Size", "NAME", "MOTP", "MOTA", "MT", "PT", "ML", "mFV", "stdFV", "hFV", "stdhFV", "miFV", "stdmiFV", "sFV", "stdmsFV"],
                    [size_name, model_name, tracking["mot_p"], tracking["mot_a"], tracking["mostly_tracked"], tracking["partially_tracked"],
                        tracking["mostly_lost"], time_metrics["fv_mean"], time_metrics["fv_std"], time_metrics["fv_huge"], time_metrics["fv_huge_std"],  time_metrics["fv_middle"], time_metrics["fv_middle_std"], time_metrics["fv_small"],
                        time_metrics["fv_small_std"]]])
        print('OOD-tracking')
        print(table.draw())
        print(latextable.draw_latex(table, caption="OOD-tracking", label="table:results"))
        with open(f'{output_path}/{model_name}_{size_name}_ood_tracking_table.txt', 'w') as file:
            file.write(table.draw())
if 'ood_detection' in task:
    
    
    #if os.stat(f'{image_path}/{model_name}_ood_detection_table.txt').st_size == 0:
    if not os.path.exists(f'{output_path}/{model_name}_ood_detection_table.txt'):
        for size_name in size_names:
            ood_track = ood_tracking[size_name]
            instance_oo = instance_ood[size_name]
            table = texttable.Texttable()
            table.set_max_width(40)
            table.set_precision(4)
            table.set_cols_align(["c","c","c", "c", "c", "c", "c", "c", "c"])
            table.add_rows([["Size","NAME","FPR95", "TPR5", "AP", "mF1", "sIoU", "PPV", "threshold" ],
                            [size_name,model_name,ood_track["tpr95_fpr"], ood_track["fpr5_tpr"], ood_track["area_PRC"], instance_oo["f1_mean"],instance_oo["sIoU_gt"], instance_oo["prec_pred"], ood_track["best_f1_threshold"]]])
            print('OOD Detection')
            print(table.draw())
            print(latextable.draw_latex(table, caption= 'OOD-detection', label="table:ood-detection"))
            with open(f'{output_path}/{model_name}_{size_name}_ood_detection_table.txt', 'w') as file:
                file.write(latextable.draw_latex(table, caption= 'OOD-detection', label="table:ood-detection"))
    else: 
        for size_name in size_names:
            ood_track = ood_tracking[size_name]
            instance_oo = instance_ood[size_name]
            file = open(f'{output_path}/{model_name}_{size_name}_ood_detection_table.txt')
            lines = file.readlines()
            index_hlines = 0
            for i,line in enumerate(lines):
                if '\hline' in line:
                    index_hlines =i 
            
            lines.insert(index_hlines+1, f'{size_name} & {model_name} & {ood_track["tpr95_fpr"]} & {ood_track["fpr5_tpr"]} & {ood_track["area_PRC"]} & {instance_oo["f1_mean"]} & {instance_oo["sIoU_gt"]} & {instance_oo["prec_pred"]} \\\n')
            lines.insert(index_hlines+2, "\hline\n")
            with open(f'{output_path}/{model_name}_ood_detection_table.txt', 'a') as file:
                file.writelines(lines)


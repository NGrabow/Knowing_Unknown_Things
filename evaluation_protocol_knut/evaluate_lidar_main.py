import numpy as np
import os
from pathlib import Path
import latextable
import texttable
import argparse
from evaluate_lidar_ood import compute_3d_ood_detection, get_detection_results
from evaluate_lidar_tracking import evaluate_all_conditions, print_results, save_results

parser = argparse.ArgumentParser()
parser.add_argument("--task", default=['ood_detection','ood_tracking'], help='choose a task, either ood detection or tracking or both')
parser.add_argument("--prediction_path", required =True, help='where are the prediction')
parser.add_argument("--output_path", required=True, help='where should the results be saved')
parser.add_argument("--model_name", required=True, help="Name of model")
args = parser.parse_args()
task = args.task
prediction_path = args.prediction_path
output_path = args.output_path
model_name = args.model_name
data_base_path = 'path/to/lidar_data_val'

sequences = [
   'clip_ood_7',
   'clip_ood_12',
   'clip_ood_14',
   'clip_ood_33',
   'clip_ood_40',
   'clip_ood_65',
   'clip_ood_82',
   'clip_ood_98',
   'clip_ood_99',
   'clip_ood_102',
   'clip_ood_106',
   'clip_ood_108',
   'clip_ood_116',
   'clip_ood_123'
]

data_type = 'val'



if 'ood_detection' in task:
    detection_results = compute_3d_ood_detection(prediction_path, sequences, data_base_path, model_name)
    get_detection_results(detection_results, output_path, model_name)

if 'ood_tracking' in task:
    dir_list = [directory for directory in Path(data_base_path).iterdir() if directory.is_dir()]
    tracking_results = evaluate_all_conditions(dataset=dir_list,
                                                io_root = Path(data_base_path),
                                                instance_prediction_path=f"{prediction_path}/tracking",
                                                method = model_name,
                                                num_cpus=1)
    print_results(tracking_results)
    save_results(all_results = tracking_results, output_dir = Path(output_path), method = model_name,)

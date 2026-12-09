#!/usr/bin/python

import numpy as np
from PIL import Image

import math
import sys


def print_error(message):
    """Print an error message and quit"""
    print('\n-----\nERROR: ' + str(message) + "\n...good bye...")
    sys.exit(-1)


class Style:
    """Class for colors"""
    RED = '\033[31;1m'
    GREEN = '\033[32;1m'
    YELLOW = '\033[33;1m'
    BLUE = '\033[34;1m'
    MAGENTA = '\033[35;1m'
    CYAN = '\033[36;1m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    ENDC = '\033[0m'


def get_color_entry(value):
    """Colored value output if colorized flag is activated."""
    if not isinstance(value, float) or math.isnan(value):
        return Style.ENDC
    if value < .20:
        return Style.RED
    elif value < .40:
        return Style.YELLOW
    elif value < .60:
        return Style.BLUE
    elif value < .80:
        return Style.CYAN
    else:
        return Style.GREEN


def generate_matrix(num_classes):
    """Generate empty confusion matrix"""
    max_id = num_classes
    return np.zeros(shape=(max_id, max_id), dtype=np.ulonglong)  # longlong for no overflows


def get_iou_score_for_label(label, conf_matrix):
    """Calculate and return IoU score for a particular label"""
    tp = np.longlong(conf_matrix[label, label])
    fn = np.longlong(conf_matrix[label, :].sum()) - tp
    notIgnored = [l for l in range(len(conf_matrix)) if not l == label]
    fp = np.longlong(conf_matrix[notIgnored, label].sum())
    denom = (tp + fp + fn)
    if denom == 0:
        return float('nan')
    return float(tp) / denom


def get_score_average(score_list):
    """Get average of scores, only computes the average over valid entries"""
    validScores = 0
    scoreSum = 0.0
    for score in score_list:
        if not math.isnan(score_list[score]):
            validScores += 1
            scoreSum += score_list[score]
    if validScores == 0:
        return float('nan')
    return scoreSum / validScores


def print_class_scores(score_list, class_names):
    """Print intersection-over-union scores for all classes"""
    print(Style.BOLD + "classes          IoU      " + Style.ENDC)
    print("--------------------------------")
    for label in range(len(class_names)):
        labelName = str(class_names[label])
        iouStr = get_color_entry(score_list[labelName]) + "{val:>5.3f}".format(val=score_list[labelName]) + Style.ENDC
        print("{:<14}: ".format(labelName) + iouStr + "    ")


def evaluate_img_lists(pred_list, gt_list, num_classes, ignore_in_eval_ids, class_names):
    """Evaluate image lists pairwise"""
    if len(pred_list) != len(gt_list):
        print_error("List of images for prediction and ground truth are not of equal size.")
    confusion_matrix = generate_matrix(num_classes)

    # Evaluate all pairs of images and save them into a matrix
    for i in range(len(pred_list)):

        # Loading all resources for evaluation and check for errors.
        pred, gt = None, None
        try:
            gt = np.array(Image.open(gt_list[i]))
        except FileNotFoundError:
            print_error("Unable to load " + gt_list[i])
        try:
            pred = np.array(Image.open(pred_list[i]))
        except FileNotFoundError:
            print_error("Unable to load " + pred_list[i])
        if pred.shape[:2] != gt.shape[:2]:
            print_error("Resolution of " + pred_list[i] + " and " + gt_list[i] + " are not equal.")
        if len(pred.shape) != 2:
            print_error("Predicted image has multiple channels.")

        confusion_matrix = evaluate_pair(pred, gt, confusion_matrix, ignore_in_eval_ids)
        print("\rImages Processed: {}".format(i + 1), end=' ')
        sys.stdout.flush()

    classScoreList = {}
    for label in range(num_classes):
        labelName = class_names[label]
        classScoreList[labelName] = get_iou_score_for_label(label, confusion_matrix)
    print("\n")
    print_class_scores(classScoreList, class_names)
    iouAvgStr = get_color_entry(get_score_average(classScoreList)) + "{avg:5.3f}".format(
        avg=get_score_average(classScoreList)) + Style.ENDC
    print("--------------------------------")
    print("Score Average : " + iouAvgStr + " (mIoU)")
    print("--------------------------------")
    print("")


def evaluate_pair(pred, gt, conf_matrix=None, ignore_in_eval_ids=None):
    """
    Main evaluation method. Evaluates pairs of prediction and ground truth with target type 'semantic_train_id',
    then updates confusion matrix
    """

    if ignore_in_eval_ids is not None:
        pred = pred[~np.isin(gt, ignore_in_eval_ids)]
        gt = gt[~np.isin(gt, ignore_in_eval_ids)]

    encoding_value = max(np.max(gt), np.max(pred)).astype(np.int32) + 1
    encoded = (gt.astype(np.int32) * encoding_value) + pred
    values, counts = np.unique(encoded, return_counts=True)
    if conf_matrix is None:
        conf_matrix = np.zeros((encoding_value, encoding_value))
    for value, c in zip(values, counts):
        pred_id = value % encoding_value
        gt_id = int((value - pred_id) / encoding_value)
        conf_matrix[gt_id][pred_id] += c
    return conf_matrix


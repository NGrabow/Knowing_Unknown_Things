from .evaluate_semantic_segmentation import evaluate_img_lists


def IoU(prediction_list, target_list, num_classes, ignore_ids, class_names, **kwargs):
    evaluate_img_lists(prediction_list, target_list, num_classes, ignore_ids, class_names)

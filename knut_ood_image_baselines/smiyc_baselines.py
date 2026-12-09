"""
The three baseline classes below share an `anomaly_score(image)` interface
adapted from SegmentMeIfYouCan/road-anomaly-benchmark's methods/baselines.py,
with the upstream checkpoint auto-download logic replaced by local checkpoint
paths. Per-class docstrings note further, class-specific sources.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils import (
    init_pytorch_DeepWV3Plus, get_softmax, get_entropy,
    init_synboost_segmentation, init_synboost_synthesis, init_synboost_dissimilarity,
    get_synboost_transformations,
)
from image_segmentation.datasets.cityscapes_labels import label2trainid
from image_dissimilarity.data.cityscapes_dataset import one_hot_encoding


class Max_softmax:
    """Code adapted from https://github.com/NVIDIA/semantic-segmentation/tree/sdcnet"""
    def __init__(self, checkpoint_path=None):
        # checkpoint_path=None initializes DeepLabV3+ (WideResNet38 trunk) with
        # random weights, skipping the pretrained-checkpoint download.
        self.model = init_pytorch_DeepWV3Plus(checkpoint_path)

    def anomaly_score(self, image):
        probs = get_softmax(self.model, image)
        return 1 - np.max(probs, axis=0)


class Entropy_max:
    """Code adapted from https://github.com/robin-chan/meta-ood"""
    def __init__(self, checkpoint_path=None):
        # Same DeepWV3Plus architecture as Max_softmax, but meant to be paired
        # with a checkpoint fine-tuned with the meta-ood entropy-maximization
        # loss on outlier exposure data (e.g. "..._epoch_4_alpha_0.9.pth").
        self.model = init_pytorch_DeepWV3Plus(checkpoint_path)

    def anomaly_score(self, image):
        return get_entropy(self.model, image)


class SynBoost:
    """Code adapted from https://github.com/giandbt/synboost via
    https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark. Requires CUDA.

    Unlike Max_softmax/Entropy_max, SynBoost is a 3-stage pipeline: a
    segmentation net, an image-resynthesis (SPADE/pix2pix-style GAN) net, and a
    dissimilarity net that scores how much the resynthesis disagrees with the
    original image. `weights_dir` must contain the `image-segmentation/`,
    `image-synthesis/`, and `image-dissimilarity/` checkpoint subdirectories.
    """

    def __init__(self, weights_dir="pretrained_weights/synboost_models", seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        torch.cuda.empty_cache()
        self.seg_net = init_synboost_segmentation(weights_dir)
        self.syn_net = init_synboost_synthesis(weights_dir)
        self.diss_net = init_synboost_dissimilarity(weights_dir)
        (self.img_transform, self.transform_semantic, self.transform_image_syn, self.vgg_diff,
         self.base_transforms_diss, self.norm_transform_diss) = get_synboost_transformations()

    def anomaly_score(self, image):
        image_og_w, image_og_h = image.size
        img = image.resize((2048, 1024))
        img_tensor = self.img_transform(img)

        # predict segmentation
        with torch.no_grad():
            seg_outs = self.seg_net(img_tensor.unsqueeze(0).cuda())

        seg_softmax_out = F.softmax(seg_outs, dim=1)
        seg_final = np.argmax(seg_outs.cpu().numpy().squeeze(), axis=0)

        # get entropy
        entropy = torch.sum(-seg_softmax_out * torch.log(seg_softmax_out), dim=1)
        entropy = (entropy - entropy.min()) / entropy.max()
        entropy *= 255  # for later use in the dissimilarity network

        # get softmax distance
        distance, _ = torch.topk(seg_softmax_out, 2, dim=1)
        result = distance[:, 0, :, :] - distance[:, 1, :, :]
        distance = 1 - (result - result.min()) / result.max()
        distance *= 255  # for later use in the dissimilarity network

        # get label map for the synthesis model
        label_out = np.zeros_like(seg_final)
        for label_id, train_id in label2trainid.items():
            label_out[np.where(seg_final == train_id)] = label_id
        label_img = Image.fromarray(label_out.astype(np.uint8))

        # prepare for synthesis
        label_tensor = self.transform_semantic(label_img) * 255.0
        label_tensor[label_tensor == 255] = 35  # 'unknown' is opt.label_nc
        image_tensor = self.transform_image_syn(img)
        # no instance map for a prediction; reuse the semantic map instead
        instance_tensor = label_tensor.clone()

        # run synthesis
        syn_input = {'label': label_tensor.unsqueeze(0), 'instance': instance_tensor.unsqueeze(0),
                     'image': image_tensor.unsqueeze(0)}
        generated = self.syn_net(syn_input, mode='inference')
        image_numpy = (np.transpose(generated.squeeze().cpu().numpy(), (1, 2, 0)) + 1) / 2.0
        synthesis_final_img = Image.fromarray((image_numpy * 255).astype(np.uint8))

        # prepare dissimilarity
        entropy_img = Image.fromarray(entropy.cpu().numpy().astype(np.uint8).squeeze())
        distance_img = Image.fromarray(distance.cpu().numpy().astype(np.uint8).squeeze())
        semantic = Image.fromarray(seg_final.astype(np.uint8))

        semantic_tensor = self.base_transforms_diss(semantic) * 255
        syn_image_tensor = self.norm_transform_diss(self.base_transforms_diss(synthesis_final_img)).unsqueeze(0).cuda()
        image_tensor = self.norm_transform_diss(self.base_transforms_diss(img)).unsqueeze(0).cuda()

        # get perceptual (softmax) difference between original and resynthesis
        perceptual_diff = self.vgg_diff(image_tensor, syn_image_tensor)
        min_v, max_v = torch.min(perceptual_diff.squeeze()), torch.max(perceptual_diff.squeeze())
        perceptual_diff = (perceptual_diff.squeeze() - min_v) / (max_v - min_v)
        perceptual_diff *= 255
        perceptual_diff_img = Image.fromarray(perceptual_diff.cpu().numpy().astype(np.uint8))

        perceptual_diff_tensor = self.base_transforms_diss(perceptual_diff_img).unsqueeze(0).cuda()
        entropy_tensor = self.base_transforms_diss(entropy_img).unsqueeze(0).cuda()
        distance_tensor = self.base_transforms_diss(distance_img).unsqueeze(0).cuda()

        # one-hot encode the semantic map ('ignore' label is 20)
        semantic_tensor[semantic_tensor == 255] = 20
        semantic_tensor = one_hot_encoding(semantic_tensor, 20).unsqueeze(0).cuda()

        # run dissimilarity
        with torch.no_grad():
            diss_pred = F.softmax(
                self.diss_net(image_tensor, syn_image_tensor, semantic_tensor, entropy_tensor,
                              perceptual_diff_tensor, distance_tensor), dim=1)
        diss_pred = diss_pred.cpu().numpy()

        # ensemble the learned dissimilarity score with the segmentation entropy
        out = diss_pred[:, 1, :, :] * 0.75 + entropy_tensor.cpu().numpy() * 0.25

        out = np.array(Image.fromarray(out.squeeze()).resize((image_og_w, image_og_h)))
        return out.astype("float32")

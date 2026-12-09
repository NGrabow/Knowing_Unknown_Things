"""
init_pytorch_DeepWV3Plus/get_softmax/get_entropy and the init_synboost_*/
get_synboost_transformations helpers are adapted from the same upstream
sources as smiyc_baselines.py (SegmentMeIfYouCan/road-anomaly-benchmark,
giandbt/synboost). save_score_map_png16/load_score_map_png16 are original.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Normalize, Resize

from image_segmentation.network.deepv3 import DeepWV3Plus
from image_segmentation.optimizer import restore_snapshot
from image_dissimilarity.models.dissimilarity_model import DissimNetPrior
from image_dissimilarity.models.vgg_features import VGG19_difference
from image_synthesis.models.pix2pix_model import Pix2PixModel


def init_pytorch_DeepWV3Plus(ckpt_path=None, num_classes=19, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Load PyTorch model", end="", flush=True)
    if device == "cuda":
        torch.cuda.empty_cache()
    network = nn.DataParallel(DeepWV3Plus(num_classes))
    print("... ok")
    if ckpt_path is not None:
        print("Checkpoint file: %s" % ckpt_path, end="", flush=True)
        network.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['state_dict'], strict=False)
        print("... ok\n")
    network = network.to(device).eval()
    return network


def get_softmax(network, image, transform=None, as_numpy=True):
    if transform is None:
        transform = Compose([ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    device = next(network.parameters()).device
    x = transform(image)
    x = x.unsqueeze_(0).to(device)
    with torch.no_grad():
        y = network(x)
    probs = F.softmax(y, 1)
    if as_numpy:
        probs = probs.data.cpu().numpy()[0].astype("float32")
    return probs


def get_entropy(network, image, transform=None, as_numpy=True):
    probs = get_softmax(network, image, transform, as_numpy=False)
    entropy = torch.div(torch.sum(-probs * torch.log(probs), dim=1), torch.log(torch.tensor(probs.shape[1])))
    if as_numpy:
        entropy = entropy.data.cpu().numpy()[0].astype("float32")
    return entropy


class SynboostSynthesisOptions:
    """Fixed options for the SynBoost synthesis (SPADE/pix2pix-style) generator,
    matching the checkpoints in pretrained_weights/synboost_models/image-synthesis.
    SynBoost is CUDA-only, matching the upstream reference implementation."""
    aspect_ratio = 2.0
    contain_dontcare_label = False
    crop_size = 512
    dataset_mode = 'cityscapes'
    gpu = 0
    init_type = 'xavier'
    init_variance = 0.02
    isTrain = False
    label_nc = 35
    mpdist = False
    name = 'image-synthesis'
    netG = 'condconv'
    ngf = 64
    no_instance = False
    norm_E = 'spectralinstance'
    norm_G = 'spectralsync_batch'
    semantic_nc = 36
    use_vae = True
    which_epoch = 'latest'
    z_dim = 256

    def __init__(self, checkpoints_dir):
        self.checkpoints_dir = str(checkpoints_dir)


def init_synboost_segmentation(weights_dir):
    net = init_pytorch_DeepWV3Plus(ckpt_path=None, device="cuda")
    net = restore_snapshot(net, Path(weights_dir) / "image-segmentation" / "cityscapes_best.pth", device="cuda")
    return net.eval()


def init_synboost_synthesis(weights_dir):
    opt = SynboostSynthesisOptions(checkpoints_dir=weights_dir)
    net = Pix2PixModel(opt)
    net.eval()
    return net


def init_synboost_dissimilarity(weights_dir):
    # architecture/semantic/correlation/prior/spade fixed to match
    # best_net_baseline_void_prior_spadedecoder_mult_3.pth (the "ours" config in
    # the upstream road-anomaly-benchmark repo). pretrained=False: this scaffolds
    # a VGG16 backbone that load_state_dict below fully overwrites anyway.
    net = DissimNetPrior(architecture='vgg16', semantic=True, pretrained=False, correlation=True,
                          prior=True, spade='decoder', num_semantic_classes=19).cuda()
    model_path = Path(weights_dir) / "image-dissimilarity" / "best_net_baseline_void_prior_spadedecoder_mult_3.pth"
    net.load_state_dict(torch.load(model_path, map_location="cuda"))
    return net.eval()


def get_synboost_transformations():
    mean_std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    img_transform = Compose([ToTensor(), Normalize(*mean_std)])

    transform_semantic = Compose([Resize(size=(256, 512), interpolation=Image.NEAREST), ToTensor()])
    transform_image_syn = Compose([Resize(size=(256, 512), interpolation=Image.BICUBIC), ToTensor(),
                                    Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    vgg_diff = VGG19_difference().cuda()
    base_transforms_diss = Compose([Resize(size=(256, 512), interpolation=Image.NEAREST), ToTensor()])
    norm_transform_diss = Compose([Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    return img_transform, transform_semantic, transform_image_syn, vgg_diff, base_transforms_diss, norm_transform_diss


def save_score_map_png16(score_map, path, score_range=(0.0, 1.0)):
    # Fixed, data-independent score_range (not per-map min/max) so quantized
    # values stay comparable across images/methods when pooled for AP/FPR.
    lo, hi = score_range
    normalized = np.clip((score_map - lo) / (hi - lo), 0.0, 1.0)
    quantized = np.round(normalized * 65535).astype(np.uint16)
    Image.fromarray(quantized).save(path)


def load_score_map_png16(path, score_range=(0.0, 1.0)):
    lo, hi = score_range
    quantized = np.array(Image.open(path))
    return quantized.astype("float32") / 65535 * (hi - lo) + lo

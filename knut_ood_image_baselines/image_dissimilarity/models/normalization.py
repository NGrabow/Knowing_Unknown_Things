"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark)"""
import torch.nn as nn
import torch.nn.functional as F


class SPADE(nn.Module):
    """SPADE normalization: conditions scale/bias of a param-free norm on the
    segmentation map. |norm_nc|: channels being normalized. |label_nc|: channels
    of the segmentation map."""

    def __init__(self, norm_nc, label_nc):
        super().__init__()

        ks = 3
        self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)

        nhidden = 128
        pw = ks // 2
        self.shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=ks, padding=pw),
            nn.ReLU())
        self.gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)
        self.beta = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)

    def forward(self, x, segmap):
        normalized = self.param_free_norm(x)

        if x.size()[2] != segmap.size()[2]:
            segmap = F.interpolate(segmap, size=x.size()[2:], mode='nearest')
        actv = self.shared(segmap)
        gamma = self.gamma(actv)
        beta = self.beta(actv)

        return normalized * (1 + gamma) + beta

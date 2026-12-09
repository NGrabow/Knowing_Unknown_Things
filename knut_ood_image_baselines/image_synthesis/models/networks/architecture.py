"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark).
Only DepthsepCCBlock is ported: it's the only building block CondConvGenerator uses."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm

from .normalization import SPADE
from .condconv import DepthConv


class DepthsepCCBlock(nn.Module):
    def __init__(self, fin, fout, opt, semantic_nc):
        super().__init__()
        self.learned_shortcut = (fin != fout)
        fmiddle = min(fin, fout)

        # layers to generate conditional convolution weights
        nhidden = 128
        self.weight_channels = fmiddle * 9
        self.gen_weights1 = nn.Sequential(
            nn.Conv2d(semantic_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(nhidden, fin * 9, kernel_size=3, padding=1))
        self.gen_weights2 = nn.Sequential(
            nn.Conv2d(semantic_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(nhidden, fout * 9, kernel_size=3, padding=1))

        self.gen_se_weights1 = nn.Sequential(
            nn.Conv2d(semantic_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(nhidden, fmiddle, kernel_size=3, padding=1),
            nn.Sigmoid())
        self.gen_se_weights2 = nn.Sequential(
            nn.Conv2d(semantic_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(nhidden, fout, kernel_size=3, padding=1),
            nn.Sigmoid())

        BNFunc = nn.SyncBatchNorm if opt.mpdist else nn.BatchNorm2d
        self.conv_0 = DepthConv(fin, opt)
        self.norm_0 = BNFunc(fmiddle, affine=True)
        self.conv_1 = nn.Conv2d(fin, fmiddle, kernel_size=1)
        self.norm_1 = BNFunc(fin, affine=True)
        self.conv_2 = DepthConv(fmiddle, opt)
        self.norm_2 = BNFunc(fmiddle, affine=True)
        self.conv_3 = nn.Conv2d(fmiddle, fout, kernel_size=1)
        if self.learned_shortcut:
            self.conv_s = spectral_norm(nn.Conv2d(fin, fout, kernel_size=1, bias=False))
            self.norm_s = SPADE(fin, semantic_nc, opt)

    def forward(self, x, seg):
        segmap = F.interpolate(seg, size=x.size()[2:], mode='nearest')
        conv_weights1 = self.gen_weights1(segmap)
        conv_weights2 = self.gen_weights2(segmap)
        se_weights1 = self.gen_se_weights1(segmap)
        se_weights2 = self.gen_se_weights2(segmap)

        x_s = self.shortcut(x, segmap)

        dx = self.norm_1(x)
        dx = self.conv_0(dx, conv_weights1)
        dx = self.conv_1(dx)
        dx = torch.mul(dx, se_weights1)
        dx = self.actvn(dx)
        dx = self.norm_2(dx)
        dx = self.conv_2(dx, conv_weights2)
        dx = self.conv_3(dx)
        dx = torch.mul(dx, se_weights2)
        dx = self.actvn(dx)

        return x_s + dx

    def shortcut(self, x, seg):
        if self.learned_shortcut:
            return self.conv_s(self.norm_s(x, seg))
        return x

    def actvn(self, x):
        return F.leaky_relu(x, 2e-1)

"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark)"""
import torch
import torch.nn as nn


class DepthConv(nn.Module):
    """Depthwise conv whose per-pixel kernel weights are predicted externally
    (conditional convolution) rather than learned as fixed parameters."""

    def __init__(self, fmiddle, opt, kw=3, padding=1, stride=1):
        super().__init__()
        self.kw = kw
        self.stride = stride
        self.unfold = nn.Unfold(kernel_size=(self.kw, self.kw), dilation=1, padding=1, stride=stride)
        # Unused in forward (kept only so this module's state_dict keys match the
        # pretrained checkpoint, which was trained with this layer present).
        BNFunc = nn.SyncBatchNorm if opt.mpdist else nn.BatchNorm2d
        self.norm_layer = BNFunc(fmiddle, affine=True)

    def forward(self, x, conv_weights):
        N, C, H, W = x.size()

        conv_weights = conv_weights.view(N * C, self.kw * self.kw, H // self.stride, W // self.stride)
        x = self.unfold(x).view(N * C, self.kw * self.kw, H // self.stride, W // self.stride)
        x = torch.mul(conv_weights, x).sum(dim=1, keepdim=False).view(N, C, H // self.stride, W // self.stride)

        return x

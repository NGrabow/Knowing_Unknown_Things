"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark)"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_network import BaseNetwork
from .normalization import get_nonspade_norm_layer
from .architecture import DepthsepCCBlock


class CondConvGenerator(BaseNetwork):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.num_upsampling_layers = 'more' if opt.dataset_mode == 'cityscapes' else 'normal'

        nf = opt.ngf
        self.sw, self.sh = self.compute_latent_vector_size(opt)

        if opt.use_vae:
            # sample from a random z vector
            self.fc = nn.Linear(opt.z_dim, 16 * nf * self.sw * self.sh)
        else:
            # deterministic: start from the downsampled segmentation map
            self.fc = nn.Conv2d(self.opt.semantic_nc, 16 * nf, 3, padding=1)

        # global-context-aware weight prediction network
        norm_layer = get_nonspade_norm_layer(opt, opt.norm_G)
        self.labelenc1 = nn.Sequential(norm_layer(nn.Conv2d(self.opt.semantic_nc, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        self.labelenc2 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))
        self.labelenc3 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))
        self.labelenc4 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))
        self.labelenc5 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))
        self.labelenc6 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))
        if self.num_upsampling_layers == 'more':
            self.labelenc7 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1, stride=2), opt), nn.LeakyReLU(0.2, True))

        # lateral for fpn
        self.labellat1 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))
        self.labellat2 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))
        self.labellat3 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))
        self.labellat4 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))
        self.labellat5 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))
        if self.num_upsampling_layers == 'more':
            self.labellat6 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 1), opt), nn.LeakyReLU(0.2, True))

        self.labeldec1 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        self.labeldec2 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        self.labeldec3 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        self.labeldec4 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        self.labeldec5 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))
        if self.num_upsampling_layers == 'more':
            self.labeldec6 = nn.Sequential(norm_layer(nn.Conv2d(nf, nf, 3, padding=1), opt), nn.LeakyReLU(0.2, True))

        # image generator
        self.head_0 = DepthsepCCBlock(16 * nf, 16 * nf, opt, opt.semantic_nc + nf)
        self.G_middle_0 = DepthsepCCBlock(16 * nf, 16 * nf, opt, opt.semantic_nc + nf)
        self.G_middle_1 = DepthsepCCBlock(16 * nf, 16 * nf, opt, opt.semantic_nc + nf)

        self.up_0 = DepthsepCCBlock(16 * nf, 8 * nf, opt, opt.semantic_nc + nf)
        self.up_1 = DepthsepCCBlock(8 * nf, 4 * nf, opt, opt.semantic_nc + nf)
        self.up_2 = DepthsepCCBlock(4 * nf, 2 * nf, opt, opt.semantic_nc + nf)
        self.up_3 = DepthsepCCBlock(2 * nf, 1 * nf, opt, opt.semantic_nc + nf)

        final_nc = nf
        self.conv_img = nn.Conv2d(final_nc, 3, 3, padding=1)
        self.up = nn.Upsample(scale_factor=2)

    def compute_latent_vector_size(self, opt):
        num_up_layers = 6 if self.num_upsampling_layers == 'more' else 5
        sw = opt.crop_size // (2 ** num_up_layers)
        sh = round(sw / opt.aspect_ratio)
        return sw, sh

    def forward(self, input, z=None):
        seg = input

        if self.opt.use_vae:
            if z is None:
                z = torch.randn(input.size(0), self.opt.z_dim, dtype=torch.float32, device=input.get_device())
            x = self.fc(z)
            x = x.view(-1, 16 * self.opt.ngf, self.sh, self.sw)
        else:
            x = F.interpolate(seg, size=(self.sh, self.sw))
            x = self.fc(x)

        seg1 = self.labelenc1(seg)
        seg2 = self.labelenc2(seg1)
        seg3 = self.labelenc3(seg2)
        seg4 = self.labelenc4(seg3)
        seg5 = self.labelenc5(seg4)
        seg6 = self.labelenc6(seg5)
        if self.num_upsampling_layers == 'more':
            seg7 = self.labelenc7(seg6)
            segout1 = seg7
            segout2 = self.labeldec1(self.up(segout1) + self.labellat1(seg6))
            segout3 = self.labeldec2(self.up(segout2) + self.labellat2(seg5))
            segout4 = self.labeldec3(self.up(segout3) + self.labellat3(seg4))
            segout5 = self.labeldec4(self.up(segout4) + self.labellat4(seg3))
            segout6 = self.labeldec5(self.up(segout5) + self.labellat5(seg2))
            segout7 = self.labeldec6(self.up(segout6) + self.labellat6(seg1))
        else:
            segout1 = seg6
            segout2 = self.labeldec1(self.up(segout1) + self.labellat1(seg5))
            segout3 = self.labeldec2(self.up(segout2) + self.labellat2(seg4))
            segout4 = self.labeldec3(self.up(segout3) + self.labellat3(seg3))
            segout5 = self.labeldec4(self.up(segout4) + self.labellat4(seg2))
            segout6 = self.labeldec5(self.up(segout5) + self.labellat5(seg1))

        x = self.head_0(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'), segout1), dim=1))

        x = self.up(x)
        x = self.G_middle_0(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'), segout2), dim=1))
        if self.num_upsampling_layers == 'more':
            x = self.up(x)
            x = self.G_middle_1(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'), segout3), dim=1))
        else:
            x = self.G_middle_1(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'), segout2), dim=1))

        x = self.up(x)
        x = self.up_0(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'),
                                     segout4 if self.num_upsampling_layers == 'more' else segout3), dim=1))

        x = self.up(x)
        x = self.up_1(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'),
                                     segout5 if self.num_upsampling_layers == 'more' else segout4), dim=1))

        x = self.up(x)
        x = self.up_2(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'),
                                     segout6 if self.num_upsampling_layers == 'more' else segout5), dim=1))

        x = self.up(x)
        x = self.up_3(x, torch.cat((F.interpolate(seg, size=x.size()[2:], mode='nearest'),
                                     segout7 if self.num_upsampling_layers == 'more' else segout6), dim=1))

        x = self.conv_img(F.leaky_relu(x, 2e-1))
        x = torch.tanh(x)

        return x

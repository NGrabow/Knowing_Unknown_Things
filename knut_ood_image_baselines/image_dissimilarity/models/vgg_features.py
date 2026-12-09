"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark)"""
import torch
import torch.nn as nn
import torchvision.models
from torch.nn.modules.upsampling import Upsample


class VGGFeatures(nn.Module):
    """4-scale VGG16 feature pyramid used to encode both the original image and
    its resynthesis before comparing them. `pretrained` is only scaffolding here:
    the whole DissimNetPrior this is nested in gets its weights overwritten by a
    checkpoint `load_state_dict` right after construction, so it's fine (and
    avoids an unnecessary ImageNet-weights download) to construct with
    pretrained=False."""

    def __init__(self, architecture='vgg16', pretrained=True):
        super().__init__()

        if 'bn' not in architecture:
            vgg16 = torchvision.models.vgg16(pretrained=pretrained)
            self.layer1 = nn.Sequential(*list(vgg16.children())[0][:4])
            self.layer2 = nn.Sequential(*list(vgg16.children())[0][4:9])
            self.layer3 = nn.Sequential(*list(vgg16.children())[0][9:16])
            self.layer4 = nn.Sequential(*list(vgg16.children())[0][16:23])
        else:
            vgg16_bn = torchvision.models.vgg16_bn(pretrained=pretrained)
            self.layer1 = nn.Sequential(*list(vgg16_bn.children())[0][:6])
            self.layer2 = nn.Sequential(*list(vgg16_bn.children())[0][6:13])
            self.layer3 = nn.Sequential(*list(vgg16_bn.children())[0][13:23])
            self.layer4 = nn.Sequential(*list(vgg16_bn.children())[0][23:33])

    def forward(self, x):
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return [x1, x2, x3, x4]


class VGG19_difference(torch.nn.Module):
    """Fixed (never checkpoint-loaded) ImageNet-pretrained VGG19 used purely as a
    perceptual-difference feature extractor between the original image and its
    resynthesis. Requires real ImageNet weights (internet access on first run, or
    a pre-populated torch hub cache) since these weights are actually used."""

    def __init__(self, requires_grad=False):
        super().__init__()
        vgg_pretrained_features = torchvision.models.vgg19(pretrained=True).features
        self.up5 = Upsample(scale_factor=16, mode='bicubic')
        self.up4 = Upsample(scale_factor=8, mode='bicubic')
        self.up3 = Upsample(scale_factor=4, mode='bicubic')
        self.up2 = Upsample(scale_factor=2, mode='bicubic')
        self.up1 = Upsample(scale_factor=1, mode='bicubic')
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]

        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(2):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(2, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X, Y):
        x1 = self.slice1(X)
        x2 = self.slice2(x1)
        x3 = self.slice3(x2)
        x4 = self.slice4(x3)
        x5 = self.slice5(x4)

        y1 = self.slice1(Y)
        y2 = self.slice2(y1)
        y3 = self.slice3(y2)
        y4 = self.slice4(y3)
        y5 = self.slice5(y4)

        feat1 = torch.mean(torch.abs(x1 - y1), dim=1).unsqueeze(0)
        feat2 = torch.mean(torch.abs(x2 - y2), dim=1).unsqueeze(0)
        feat3 = torch.mean(torch.abs(x3 - y3), dim=1).unsqueeze(0)
        feat4 = torch.mean(torch.abs(x4 - y4), dim=1).unsqueeze(0)
        feat5 = torch.mean(torch.abs(x5 - y5), dim=1).unsqueeze(0)

        img_5 = self.up5(feat5)
        img_4 = self.up4(feat4)
        img_3 = self.up3(feat3)
        img_2 = self.up2(feat2)
        img_1 = self.up1(feat1)
        perceptual_diff = (self.weights[0] * img_1 + self.weights[1] * img_2 + self.weights[2] * img_3
                            + self.weights[3] * img_4 + self.weights[4] * img_5)

        return perceptual_diff

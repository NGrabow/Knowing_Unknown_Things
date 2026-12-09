"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark)"""
import torch.nn as nn


class SemanticEncoder(nn.Module):
    """Semantic encoder as described in 'Detecting the Unexpected via Image
    Resynthesis'."""

    def __init__(self, architecture='vgg16', in_channels=19, num_hidden_layers=4, base_feature_size=32):
        super().__init__()

        self.hidden_layers = nn.ModuleList()
        use_bn = 'bn' in architecture

        for idx in range(num_hidden_layers):
            if idx == 0:
                layers = [nn.Conv2d(in_channels, base_feature_size, kernel_size=7, padding=3, stride=1)]
                out_channels = base_feature_size
            else:
                out_channels = in_channels * 2
                layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=2)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            self.hidden_layers.append(nn.Sequential(*layers))
            in_channels = out_channels

    def forward(self, x):
        output = []
        for layer in self.hidden_layers:
            x = layer(x)
            output.append(x)
        return output

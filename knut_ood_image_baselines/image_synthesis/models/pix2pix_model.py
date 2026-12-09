"""Code adapted from giandbt/synboost (via SegmentMeIfYouCan/road-anomaly-benchmark).
Trimmed to inference only: no discriminator, no loss computation, no training modes."""
import os
import torch

from .networks.base_network import BaseNetwork
from .networks.generator import CondConvGenerator
from .networks.encoder import ConvEncoder


def create_network(cls, opt):
    net = cls(opt)
    net.print_network()
    assert torch.cuda.is_available()
    net.cuda(opt.gpu)
    net.init_weights(opt.init_type, opt.init_variance)
    return net


def load_network(net, label, epoch, opt):
    save_filename = '%s_net_%s.pth' % (epoch, label)
    save_path = os.path.join(opt.checkpoints_dir, opt.name, save_filename)
    weights = torch.load(save_path, map_location=torch.device('cpu'))
    net.load_state_dict(weights)
    return net


class Pix2PixModel(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.FloatTensor = torch.cuda.FloatTensor
        self.BoolTensor = torch.cuda.BoolTensor

        self.netG, self.netE = self.initialize_networks(opt)

    def forward(self, data, mode):
        assert mode == 'inference', "this trimmed Pix2PixModel only supports mode='inference'"
        input_semantics, real_image = self.preprocess_input(data)
        with torch.no_grad():
            fake_image, _ = self.generate_fake(input_semantics, real_image)
        return fake_image

    def initialize_networks(self, opt):
        netG = create_network(CondConvGenerator, opt)
        netE = create_network(ConvEncoder, opt) if opt.use_vae else None

        netG = load_network(netG, 'G', opt.which_epoch, opt)
        if opt.use_vae:
            netE = load_network(netE, 'E', opt.which_epoch, opt)

        return netG, netE

    def preprocess_input(self, data):
        data['label'] = data['label'].long().cuda(self.opt.gpu)
        data['instance'] = data['instance'].cuda(self.opt.gpu)
        data['image'] = data['image'].cuda(self.opt.gpu)

        label_map = data['label']
        bs, _, h, w = label_map.size()
        nc = self.opt.label_nc + 1 if self.opt.contain_dontcare_label else self.opt.label_nc
        input_label = self.FloatTensor(bs, nc, h, w).zero_()
        input_semantics = input_label.scatter_(1, label_map, 1.0)

        if not self.opt.no_instance:
            instance_edge_map = self.get_edges(data['instance'])
            input_semantics = torch.cat((input_semantics, instance_edge_map), dim=1)

        return input_semantics, data['image']

    def encode_z(self, real_image):
        mu, logvar = self.netE(real_image)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def generate_fake(self, input_semantics, real_image):
        z = None
        if self.opt.use_vae:
            z, _, _ = self.encode_z(real_image)

        fake_image = self.netG(input_semantics, z=z)
        return fake_image, None

    def get_edges(self, t):
        edge = self.BoolTensor(t.size()).zero_()
        edge[:, :, :, 1:] = edge[:, :, :, 1:] | (t[:, :, :, 1:] != t[:, :, :, :-1])
        edge[:, :, :, :-1] = edge[:, :, :, :-1] | (t[:, :, :, 1:] != t[:, :, :, :-1])
        edge[:, :, 1:, :] = edge[:, :, 1:, :] | (t[:, :, 1:, :] != t[:, :, :-1, :])
        edge[:, :, :-1, :] = edge[:, :, :-1, :] | (t[:, :, 1:, :] != t[:, :, :-1, :])
        return edge.float()

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps.mul(std) + mu

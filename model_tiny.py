"""
Tiny BraggNN mentioned in the paper entitled 'Neural Architecture Codesign for Fast Physics Applications'
"""

import torch


def model_init(m):
    if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.zeros_(m.bias)


class NLB(torch.nn.Module):
    def __init__(self, in_ch, relu_a=0.01):
        self.inter_ch = torch.div(in_ch, 2, rounding_mode='floor').item()
        # For torch==1.6.0
        #self.inter_ch = torch.floor_divide(in_ch, 2).item()
        super().__init__()
        self.theta_layer = torch.nn.Conv2d(in_channels=in_ch, out_channels=self.inter_ch, \
                            kernel_size=1, padding=0)
        self.phi_layer   = torch.nn.Conv2d(in_channels=in_ch, out_channels=self.inter_ch, \
                            kernel_size=1, padding=0)
        self.g_layer     = torch.nn.Conv2d(in_channels=in_ch, out_channels=self.inter_ch, \
                            kernel_size=1, padding=0)
        self.atten_act   = torch.nn.Softmax(dim=-1)
        self.out_cnn     = torch.nn.Conv2d(in_channels=self.inter_ch, out_channels=in_ch, \
                            kernel_size=1, padding=0)

    def forward(self, x):
        mbsz, _, h, w = x.size()

        theta = self.theta_layer(x).view(mbsz, self.inter_ch, -1).permute(0, 2, 1)
        phi   = self.phi_layer(x).view(mbsz, self.inter_ch, -1)
        g     = self.g_layer(x).view(mbsz, self.inter_ch, -1).permute(0, 2, 1)

        theta_phi = self.atten_act(torch.matmul(theta, phi))

        theta_phi_g = torch.matmul(theta_phi, g).permute(0, 2, 1).view(mbsz, self.inter_ch, h, w)

        _out_tmp = self.out_cnn(theta_phi_g)
        _out_tmp = torch.add(_out_tmp, x)

        return _out_tmp


class BraggNN(torch.nn.Module):
    def __init__(self, imgsz, fcsz=(64, 32, 16, 8)):
        super().__init__()
        fsz = imgsz
        self.conv_layer_0 = torch.nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=0)
        self.linear_layer_0 = torch.nn.Linear(648, 32)
        self.leakyrelu_0 = torch.nn.LeakyReLU()
        self.linear_layer_1 = torch.nn.Linear(32, 32)
        self.leakyrelu_1 = torch.nn.LeakyReLU()
        self.linear_layer_2 = torch.nn.Linear(32, 32)
        self.bn_0 = torch.nn.BatchNorm1d(32)
        self.leakyrelu_2 = torch.nn.LeakyReLU()
        self.linear_layer_3 = torch.nn.Linear(32, 2)
        self.bn_1 = torch.nn.BatchNorm1d(2)

    def forward(self, x):
        x = self.conv_layer_0(x)
        x = torch.flatten(x, start_dim=1)
        x = self.linear_layer_0(x)
        x = self.leakyrelu_0(x)
        x = self.linear_layer_1(x)
        x = self.leakyrelu_1(x)
        x = self.linear_layer_2(x)
        x = self.bn_0(x)
        x = self.leakyrelu_2(x)
        x = self.linear_layer_3(x)
        x = self.bn_1(x)
        return x

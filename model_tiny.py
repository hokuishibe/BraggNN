"""
Tiny BraggNN mentioned in the paper entitled 'Neural Architecture Codesign for Fast Physics Applications'
"""

import torch


def model_init(m):
    if isinstance(m, torch.nn.Conv2d) or isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.zeros_(m.bias)


class BraggNN(torch.nn.Module):
    def __init__(self, imgsz, fcsz=(64, 32, 16, 8)):
        super().__init__()
        fsz = imgsz
        self.conv_layer_0 = torch.nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=0)
        self.linear_layer_0 = torch.nn.Linear(648, 32)
        self.relu_0 = torch.nn.ReLU()
        self.linear_layer_1 = torch.nn.Linear(32, 32)
        self.relu_1 = torch.nn.ReLU()
        self.linear_layer_2 = torch.nn.Linear(32, 32)
        self.bn_0 = torch.nn.BatchNorm1d(32)
        self.relu_2 = torch.nn.ReLU()
        self.linear_layer_3 = torch.nn.Linear(32, 2)
        self.bn_1 = torch.nn.BatchNorm1d(2)

    def forward(self, x):
        x = self.conv_layer_0(x)
        x = torch.flatten(x, start_dim=1)
        x = self.linear_layer_0(x)
        x = self.relu_0(x)
        x = self.linear_layer_1(x)
        x = self.relu_1(x)
        x = self.linear_layer_2(x)
        x = self.bn_0(x)
        x = self.relu_2(x)
        x = self.linear_layer_3(x)
        x = self.bn_1(x)
        return x

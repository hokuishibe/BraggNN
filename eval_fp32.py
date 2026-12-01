#!/usr/bin/env python3
"""Evaluate fp32 checkpoints on the validation set with both LeakyReLU and ReLU."""
import numpy as np
import torch

from dataset import BraggNNDataset
from model import NLB

# (label, checkpoint, attention, psz, activation it was trained with)
CHECKPOINTS = [
    ("pretrained aug0",       "models/fc16_8_4_2-sz11-aug0.pth",      "nlb",  11, "leaky"),
    ("pretrained",            "models/fc16_8_4_2-sz11.pth",           "nlb",  11, "leaky"),
    ("pretrained",            "models/fc16_8_4_2-sz15.pth",           "nlb",  15, "leaky"),
    ("pretrained",            "models/fc32_16_8_4-sz11.pth",          "nlb",  11, "leaky"),
    ("pretrained",            "models/fc32_16_8_4-sz15.pth",          "nlb",  15, "leaky"),
    ("retrained NLB",         "relu-itrOut/mdl-it00379.pth",          "nlb",  11, "relu"),
    ("retrained NLB",         "psz11reluFC32-itrOut/mdl-it00478.pth", "nlb",  11, "relu"),
    ("retrained no NLB",      "noNLB-itrOut/mdl-it00432.pth",         "none", 11, "relu"),
    ("retrained no NLB",      "psz9noNLB-itrOut/mdl-it00407.pth",     "none",  9, "relu"),
    ("retrained no NLB",      "psz11leakyrelunoNLB-itrOut/mdl-it00498.pth",         "none", 11, "leaky"),
    ("retrained no NLB",      "psz11relunoNLBFC64_32_16_8-itrOut/mdl-it00439.pth",  "none", 11, "relu"),
    ("retrained no NLB",      "psz11relunoNLBFC16_16_16_16-itrOut/mdl-it00375.pth", "none", 11, "relu"),
    ("retrained SE",          "se-itrOut/mdl-it00137.pth",            "se",   11, "relu"),
    ("retrained SE",          "se-wLeakyReLU-itrOut/mdl-it00499.pth", "se",   11, "leaky"),
]


def make_act(act):
    return torch.nn.LeakyReLU(0.01) if act == "leaky" else torch.nn.ReLU()


class SE(torch.nn.Module):
    def __init__(self, in_ch, act, r=4):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, in_ch // r, 1), make_act(act),
            torch.nn.Conv2d(in_ch // r, in_ch, 1), torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class BraggNN(torch.nn.Module):
    def __init__(self, imgsz, fcsz, attention, act):
        super().__init__()
        cnn_out_chs = (64, 32, 8)
        ops, ic, fsz = [], 1, imgsz
        for oc in cnn_out_chs:
            ops += [torch.nn.Conv2d(ic, oc, kernel_size=3), make_act(act)]
            ic, fsz = oc, fsz - 2
        self.cnn_layers = torch.nn.Sequential(*ops)
        dense, ic = [], fsz * fsz * cnn_out_chs[-1]
        for oc in fcsz:
            dense += [torch.nn.Linear(ic, oc), make_act(act)]
            ic = oc
        self.dense_layers = torch.nn.Sequential(*dense, torch.nn.Linear(ic, 2))
        self.attention = attention
        if attention == "nlb":
            self.nlb = NLB(in_ch=cnn_out_chs[0])
        elif attention == "se":
            self.se = SE(cnn_out_chs[0], act)

    def forward(self, x):
        x = self.cnn_layers[0](x)
        if self.attention == "nlb":
            x = self.nlb(x)
        elif self.attention == "se":
            x = self.se(x)
        x = self.cnn_layers[1:](x)
        return self.dense_layers(x.flatten(start_dim=1))


def load(path, psz, attention, act):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    fcsz = tuple(sd[k].shape[0] for k in sorted(k for k in sd if k.startswith("dense_layers") and k.endswith("weight"))
                 if not k.startswith("dense_layers.8"))
    model = BraggNN(psz, fcsz, attention, act).eval()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"{path}: missing {missing}"
    unused = {k.split(".")[0] for k in unexpected}
    assert unused <= {"nlb", "se", "res_conv"} - {attention}, f"{path}: unexpected {unexpected}"
    return model, fcsz


def main():
    data = {}
    print(f"{'model':18s} {'checkpoint':38s} {'psz':>3s} {'fcsz':10s} {'trained':7s} "
          f"{'MAE w/ LeakyReLU':>18s} {'MAE w/ ReLU':>18s}")
    for label, path, attention, psz, trained in CHECKPOINTS:
        if psz not in data:
            ds = BraggNNDataset(psz=psz, rnd_shift=0, use="validation")
            data[psz] = (torch.from_numpy(np.stack([ds[i][0] for i in range(len(ds))]).astype(np.float32)),
                         np.stack([ds[i][1] for i in range(len(ds))]))
            del ds  # holds the raw frames (several GB)
        X, gt = data[psz]
        maes = []
        for act in ("leaky", "relu"):
            model, fcsz = load(path, psz, attention, act)
            with torch.no_grad():
                pred = model(X).numpy()
            maes.append((np.abs(pred - gt) * psz).mean(axis=0))
        cols = [f"({m[0]:.4f}, {m[1]:.4f})" + ("*" if a == trained else " ") for m, a in zip(maes, ("leaky", "relu"))]
        print(f"{label:18s} {path:38s} {psz:3d} {'_'.join(map(str, fcsz)):10s} {trained:7s} {cols[0]:>18s} {cols[1]:>18s}")
    print("* = activation the checkpoint was trained with; validation samples: "
          + ", ".join(f"psz{p}={len(d[1])}" for p, d in data.items()))


if __name__ == "__main__":
    main()

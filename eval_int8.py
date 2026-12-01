#!/usr/bin/env python3
"""Quantize every checkpoint in eval_fp32.CHECKPOINTS with GemminiQuantizer and evaluate int8 MAE.

GemminiQuantizer is imported from $GEMMINI_SRC (default ../executorch, branch gemmini-quantizer).
"""
import os
import sys

import numpy as np
import torch
import torchao.quantization.pt2e  # noqa: F401  registers quantized_decomposed ops

sys.path.insert(0, os.environ.get("GEMMINI_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                               "..", "executorch")))
from backends.gemmini.quantizer import GemminiQuantizer, get_symmetric_quantization_config  # noqa: E402
from torchao.quantization.pt2e import allow_exported_model_train_eval
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from dataset import BraggNNDataset
from eval_fp32 import CHECKPOINTS, load

BATCH = 512


def quantize(model, psz, calib):
    batch = torch.export.Dim("batch", min=1, max=BATCH)
    exported = torch.export.export(model, (torch.randn(2, 1, psz, psz),),
                                   dynamic_shapes=({0: batch},)).module()
    prepared = prepare_pt2e(exported, GemminiQuantizer().set_global(get_symmetric_quantization_config()))
    allow_exported_model_train_eval(prepared)
    prepared.eval()
    with torch.no_grad():
        for i in range(0, len(calib), BATCH):
            prepared(calib[i:i + BATCH])
    return convert_pt2e(prepared)


def main():
    data = {}
    print(f"{'model':18s} {'checkpoint':38s} {'psz':>3s} {'fcsz':10s} {'trained':7s} "
          f"{'int8 MAE w/ LeakyReLU':>22s} {'int8 MAE w/ ReLU':>18s}")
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
            qmodel = quantize(model, psz, X)  # calibrated on validation, like pt2e-quantize.py
            with torch.no_grad():
                pred = torch.cat([qmodel(X[i:i + BATCH]) for i in range(0, len(X), BATCH)]).numpy()
            maes.append((np.abs(pred - gt) * psz).mean(axis=0))
        cols = [f"({m[0]:.4f}, {m[1]:.4f})" + ("*" if a == trained else " ") for m, a in zip(maes, ("leaky", "relu"))]
        print(f"{label:18s} {path:38s} {psz:3d} {'_'.join(map(str, fcsz)):10s} {trained:7s} "
              f"{cols[0]:>22s} {cols[1]:>18s}", flush=True)
    print("* = activation the checkpoint was trained with; calibration and evaluation on the validation set")


if __name__ == "__main__":
    main()

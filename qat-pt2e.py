"""Quantization-aware training (QAT) for BraggNN using the PT2E flow.

Flow: FP32 checkpoint -> torch.export (dynamic batch) -> prepare_qat_pt2e
      -> fine-tune with fake-quant -> freeze observers -> convert_pt2e -> save.

Example:
  python qat-pt2e.py -ckpt models/fc16_8_4_2-sz11.pth -psz 11 -fcsz 16_8_4_2 \
      -quantizer gemmini -epochs 20 -lr 1e-4 -out models/qat_int8_16_8_4_2-sz11.pth

Data: BraggNNDataset train / validation split. Calibration and training use train,
epoch selection and reported numbers use validation.
"""
import argparse, copy, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.export import Dim

from dataset import BraggNNDataset
from util import s2ituple

from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, prepare_qat_pt2e, convert_pt2e
from torchao.quantization.pt2e import (
    FusedMovingAvgObsFakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    disable_observer,
    enable_observer,
    move_exported_model_to_train,
    move_exported_model_to_eval,
)
from torchao.quantization.pt2e.quantizer import QuantizationConfig, QuantizationSpec

parser = argparse.ArgumentParser(description='BraggNN QAT (PT2E)')
parser.add_argument('-ckpt',      type=str, required=True, help='FP32 state_dict to start from')
parser.add_argument('-arch',      type=str, default='wo_nlb', choices=['wo_nlb', 'nlb', 'tiny'], help='model_wo_nlb.py / model.py / model_tiny.py')
parser.add_argument('-psz',       type=int, default=11)
parser.add_argument('-fcsz',      type=s2ituple, default='16_8_4_2')
parser.add_argument('-quantizer', type=str, default='gemmini', choices=['gemmini', 'xnnpack'])
parser.add_argument('-epochs',    type=int, default=20)
parser.add_argument('-freeze_obs',type=int, default=-1, help='epoch at which to freeze scales (default: epochs*3//4)')
parser.add_argument('-lr',        type=float, default=1e-4)
parser.add_argument('-mbsz',      type=int, default=512)
parser.add_argument('-aug',       type=int, default=1)
parser.add_argument('-ptq',       action='store_true', help='PTQ baseline with the same calibration data (no training)')
parser.add_argument('-calib_iters', type=int, default=20, help='train batches used to calibrate before QAT/PTQ')
parser.add_argument('-max_iters', type=int, default=0, help='limit iterations/epoch (debug)')
parser.add_argument('-gpus',      type=str, default='0')
parser.add_argument('-out',       type=str, required=True)
args = parser.parse_args()

os.environ.setdefault('CUDA_VISIBLE_DEVICES', args.gpus)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def gemmini_qat_config(act_qmin=-127, act_qmax=127, w_qmin=-127, w_qmax=127, per_channel=False):
    """QAT counterpart of backends.gemmini.quantizer.get_symmetric_quantization_config.

    PTQ uses Histogram/MinMax observers; QAT needs FakeQuantize modules so the
    forward pass sees quantization error and gradients flow via the STE.
    """
    act = QuantizationSpec(
        dtype=torch.int8, quant_min=act_qmin, quant_max=act_qmax,
        qscheme=torch.per_tensor_symmetric,
        observer_or_fake_quant_ctr=FusedMovingAvgObsFakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver, eps=2**-12),
    )
    w_obs = MovingAveragePerChannelMinMaxObserver if per_channel else MovingAverageMinMaxObserver
    weight = QuantizationSpec(
        dtype=torch.int8, quant_min=w_qmin, quant_max=w_qmax,
        qscheme=torch.per_channel_symmetric if per_channel else torch.per_tensor_symmetric,
        ch_axis=0 if per_channel else None,
        observer_or_fake_quant_ctr=FusedMovingAvgObsFakeQuantize.with_args(
            observer=w_obs, eps=2**-12),
    )
    return QuantizationConfig(act, act, weight, None, is_qat=True)


def build_quantizer(kind, has_nlb, ptq=False):
    if kind == 'xnnpack':
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            XNNPACKQuantizer, get_symmetric_quantization_config)
        return XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_qat=not ptq))

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'executorch'))
    from backends.gemmini.quantizer import GemminiQuantizer, get_symmetric_quantization_config
    cfg = get_symmetric_quantization_config if ptq else gemmini_qat_config
    q = GemminiQuantizer().set_global(cfg())
    if has_nlb:  # same narrow range for attention projections as gemmini_quantizer.py
        narrow = cfg(act_qmin=-8, act_qmax=8)
        q = q.set_module_name('nlb.theta_layer', narrow).set_module_name('nlb.phi_layer', narrow)
    return q


def propagate_conv_module_stack(gm):
    # Same fix as gemmini_quantizer.py so set_module_name() matches conv weight/bias get_attrs.
    for n in gm.graph.nodes:
        if n.op == 'call_function' and 'conv2d' in str(n.target):
            stack = n.meta.get('nn_module_stack')
            if stack:
                for a in n.args[1:3]:
                    if hasattr(a, 'meta') and a.op == 'get_attr':
                        a.meta['nn_module_stack'] = stack


@torch.no_grad()
def fold_linear_bn(model):
    """Fold every Linear -> BatchNorm1d pair (model_tiny.py) into the Linear, BN -> Identity.

    PT2E QAT only folds conv+bn, and Gemmini has no BN op, so BN is folded into
    the preceding Linear before QAT using the trained running statistics.
    """
    names = [n for n, _ in model.named_children()]
    mods = dict(model.named_children())
    for prev, cur in zip(names, names[1:]):
        lin, bn = mods[prev], mods[cur]
        if isinstance(lin, torch.nn.Linear) and isinstance(bn, torch.nn.BatchNorm1d):
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            lin.weight.mul_(s[:, None])
            lin.bias.copy_((lin.bias - bn.running_mean) * s + bn.bias)
            setattr(model, cur, torch.nn.Identity())
            print(f'folded {cur} into {prev}')
    return model


def _device(model):
    t = next(iter(list(model.parameters()) + list(model.buffers())), None)
    return t.device if t is not None else torch.device('cpu')


@torch.no_grad()
def calibrate(model, dl, n_iters):
    for it, (X, _) in enumerate(dl):
        if it >= n_iters:
            break
        model(X.to(_device(model)))


@torch.no_grad()
def evaluate_fp32(model, dl):
    return evaluate(model, dl, exported=False)


@torch.no_grad()
def evaluate(model, dl, exported=True):
    if exported:
        move_exported_model_to_eval(model)
    else:
        model.eval()
    pred, gt = [], []
    for X, y in dl:
        pred.append(model(X.to(_device(model))).cpu().numpy()); gt.append(y.numpy())
    pred, gt = np.concatenate(pred), np.concatenate(gt)
    l2 = np.sqrt(((gt - pred) ** 2).sum(axis=1)) * args.psz
    return l2.mean(), np.percentile(l2, (50, 75, 95, 99.5))


def main():
    if args.arch == 'nlb':
        from model import BraggNN
    elif args.arch == 'tiny':
        from model_tiny import BraggNN
    else:
        from model_wo_nlb import BraggNN

    ds_train = BraggNNDataset(psz=args.psz, rnd_shift=args.aug, use='train')
    ds_valid = BraggNNDataset(psz=args.psz, rnd_shift=0, use='validation')
    print(f'train {len(ds_train)}, validation {len(ds_valid)} samples')
    dl_train = DataLoader(ds_train, batch_size=args.mbsz, shuffle=True, num_workers=8, drop_last=True, pin_memory=True)
    dl_valid = DataLoader(ds_valid, batch_size=args.mbsz, shuffle=False, num_workers=8, drop_last=False, pin_memory=True)

    fp32 = BraggNN(imgsz=args.psz, fcsz=args.fcsz)
    fp32.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    fp32.eval()
    fold_linear_bn(fp32)
    report('FP32 (BN folded)', lambda dl: evaluate_fp32(fp32, dl), dl_valid)
    fp32.train()

    # Dynamic batch dim so we can train with real mini-batches (PTQ script exports with batch=1).
    example = (torch.randn(2, 1, args.psz, args.psz),)
    gm = torch.export.export(fp32, example, dynamic_shapes=({0: Dim('batch', min=1)},)).module()
    propagate_conv_module_stack(gm)

    quantizer = build_quantizer(args.quantizer, args.arch == 'nlb', ptq=args.ptq)
    if args.ptq:
        prepared = prepare_pt2e(gm, quantizer).to(dev)
        move_exported_model_to_eval(prepared)
        calibrate(prepared, dl_train, args.calib_iters)
        finish(prepared, dl_valid)
        return

    prepared = prepare_qat_pt2e(gm, quantizer).to(dev)
    # Initialise scales from training data (observers on, no weight update).
    move_exported_model_to_eval(prepared)
    calibrate(prepared, dl_train, args.calib_iters)

    opt = torch.optim.Adam(prepared.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = torch.nn.MSELoss()
    freeze_ep = args.freeze_obs if args.freeze_obs >= 0 else args.epochs * 3 // 4

    frozen = False

    def eval_frozen():
        # Never let validation data update the scales.
        prepared.apply(disable_observer)
        r = evaluate(prepared, dl_valid)
        if not frozen:
            prepared.apply(enable_observer)
        return r

    m, p = eval_frozen()
    print(f'[QAT init (fake-quant)] valid l2 avg {m:.4f}  50/75/95/99.5th {np.round(p, 3)}')
    best_ep, best_val, best_state = -1, m, copy.deepcopy(prepared.state_dict())

    for ep in range(args.epochs):
        if ep == freeze_ep:
            prepared.apply(disable_observer)  # freeze scales/zero-points, keep fake-quant on
            frozen = True
            print(f'[ep {ep}] observers frozen')
        move_exported_model_to_train(prepared)
        tick = time.time()
        for it, (X, y) in enumerate(dl_train):
            if args.max_iters and it >= args.max_iters:
                break
            opt.zero_grad()
            loss = crit(prepared(X.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
        sched.step()
        m, p = eval_frozen()
        print(f'[ep {ep:03d}] loss {args.psz * loss.item():.4f}  valid l2 avg {m:.4f}  '
              f'50/75/95/99.5th {np.round(p, 3)}  ({time.time() - tick:.1f}s)')
        if m < best_val:
            best_ep, best_val, best_state = ep, m, copy.deepcopy(prepared.state_dict())

    # Keep the epoch with the best validation error (weights + fake-quant scales).
    print(f'best validation epoch: {best_ep} (avg {best_val:.4f}; -1 = before training)')
    prepared.load_state_dict(best_state)
    prepared.apply(disable_observer)
    finish(prepared, dl_valid)


def report(tag, eval_fn, dl_valid):
    m, p = eval_fn(dl_valid)
    print(f'[{tag}] valid l2 avg {m:.4f}  50/75/95/99.5th {np.round(p, 3)}')


def finish(prepared, dl_valid):
    prepared = prepared.cpu()
    move_exported_model_to_eval(prepared)
    quantized = convert_pt2e(prepared)
    report('int8 converted', lambda dl: evaluate(quantized, dl), dl_valid)

    test_input = (torch.zeros(1, 1, args.psz, args.psz),)
    ep_q = torch.export.export(quantized, test_input)
    torch.export.save(ep_q, args.out)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()

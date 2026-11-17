"""Save a trained SwinIR checkpoint with only the weights main_test_swinir.py needs.

The shifted-window attention masks and relative-position indexes are buffers the model
rebuilds when it is created, so they are left out. That cuts the file from about 16.8 MB
to about 3.2 MB.

    python scripts/export_model.py masked_denoising/extra_noise_progressive/models/final_model.pth trained_models/extra_noise_progressive.pth
"""
import argparse
import os
from collections import OrderedDict

import torch

REBUILT_BUFFERS = ('attn_mask', 'relative_position_index')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src', help='checkpoint written by main_train_psnr.py')
    parser.add_argument('dst', help='where to save the smaller checkpoint')
    args = parser.parse_args()

    state = torch.load(args.src, map_location='cpu', weights_only=True)
    for key in ('params', 'params_ema'):
        if key in state:
            state = state[key]
            break
    params = OrderedDict()
    for k, v in state.items():
        k = k[len('module.'):] if k.startswith('module.') else k
        if not k.endswith(REBUILT_BUFFERS):
            params[k] = v.detach().clone().float()
    os.makedirs(os.path.dirname(args.dst) or '.', exist_ok=True)
    torch.save({'params': params}, args.dst)
    n = sum(v.numel() for v in params.values())
    print(f'{args.src} -> {args.dst}: {len(params)} tensors, {n:,d} values, '
          f'{os.path.getsize(args.dst) / 2**20:.2f} MB')


if __name__ == '__main__':
    main()

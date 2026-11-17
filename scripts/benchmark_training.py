"""Time training iterations with and without mixed precision and gradient checkpointing.

Each setting builds the model from the options file, runs `--warmup` training iterations,
then times `--iters` more on one fixed random batch on the GPU, so data loading is left out.
It reports seconds per iteration and the peak GPU memory PyTorch allocated.

    python scripts/benchmark_training.py --opt options/masked_denoising/extra_noise_progressive.json --batch 16
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import utils_option as option  # noqa: E402
from models.select_model import define_Model  # noqa: E402

SETTINGS = {
    'plain': dict(use_amp=False, use_checkpoint=False),
    'amp': dict(use_amp=True, use_checkpoint=False),
    'amp_ckpt': dict(use_amp=True, use_checkpoint=True),
}


def run(opt_path, setting, batch, patch, warmup, iters, seed):
    opt = option.parse(opt_path, is_train=True)
    opt['path']['pretrained_netG'] = None
    opt['path']['pretrained_netE'] = None
    opt['path']['pretrained_optimizerG'] = None
    opt['train']['use_amp'] = SETTINGS[setting]['use_amp']
    opt['netG']['use_checkpoint'] = SETTINGS[setting]['use_checkpoint']
    opt = option.dict_to_nonedict(opt)

    torch.manual_seed(seed)
    model = define_Model(opt)
    model.init_train()
    data = {'L': torch.rand(batch, 3, patch, patch), 'H': torch.rand(batch, 3, patch, patch)}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(warmup):
            model.feed_data(data)
            model.optimize_parameters(step)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(iters):
            model.feed_data(data)
            model.optimize_parameters(warmup + step)
        torch.cuda.synchronize()
        sec_per_iter = (time.perf_counter() - start) / iters
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        result = dict(setting=setting, batch=batch, patch=patch, sec_per_iter=sec_per_iter, peak_mb=peak_mb,
                      loss=model.log_dict['G_loss'])
    except torch.OutOfMemoryError:
        result = dict(setting=setting, batch=batch, patch=patch, sec_per_iter=None, peak_mb=None, loss=None,
                      note='out of GPU memory')
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', default='options/masked_denoising/extra_noise_progressive.json')
    parser.add_argument('--batch', type=int, nargs='+', default=[16])
    parser.add_argument('--patch', type=int, default=64)
    parser.add_argument('--settings', nargs='+', default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=None, help='optional JSON file for the results')
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    print(f'GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}')
    results = []
    for batch in args.batch:
        for setting in args.settings:
            r = run(args.opt, setting, batch, args.patch, args.warmup, args.iters, args.seed)
            results.append(r)
            if r['sec_per_iter'] is None:
                print(f'{setting:9s} batch {batch:3d}: {r["note"]}')
            else:
                print(f'{setting:9s} batch {batch:3d}: {r["sec_per_iter"]:.4f} s/iter, '
                      f'peak {r["peak_mb"]:.0f} MB, loss {r["loss"]:.4f}')

    print('\n| Setting | Batch | Seconds per iteration | Peak GPU memory (MB) |')
    print('|---|---|---|---|')
    for r in results:
        if r['sec_per_iter'] is None:
            print(f'| {r["setting"]} | {r["batch"]} | {r["note"]} | {r["note"]} |')
        else:
            print(f'| {r["setting"]} | {r["batch"]} | {r["sec_per_iter"]:.3f} | {r["peak_mb"]:.0f} |')
    if args.out:
        info = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                    warmup=args.warmup, iters=args.iters, results=results)
        with open(args.out, 'w') as f:
            json.dump(info, f, indent=2)


if __name__ == '__main__':
    main()

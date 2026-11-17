"""Score the noisy test images themselves against the clean ones, as a no-denoising reference.

Uses the same PSNR, SSIM and LPIPS code and the same 1-pixel border as main_test_swinir.py.

    python scripts/score_inputs.py --folder_gt testset/McM/HR --folder_lq testset/McM/McM_poisson_20 --out results/eval/noisy_input/McM_poisson_20/metrics.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import lpips
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import utils_image as util  # noqa: E402


def to_lpips_tensor(img_bgr):
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder_gt', default='testset/McM/HR')
    parser.add_argument('--folder_lq', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--border', type=int, default=1)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    scores = {k: [] for k in ('psnr', 'ssim', 'psnr_y', 'ssim_y', 'lpips')}
    per_image = {}
    for path in sorted(glob.glob(os.path.join(args.folder_gt, '*'))):
        name = os.path.splitext(os.path.basename(path))[0]
        gt = cv2.imread(path, cv2.IMREAD_COLOR)
        lq = cv2.imread(os.path.join(args.folder_lq, name + '.png'), cv2.IMREAD_COLOR)
        if lq is None:
            lq = cv2.imread(os.path.join(args.folder_lq, name + '.tif'), cv2.IMREAD_COLOR)
        if lq is None:
            raise FileNotFoundError(f'No noisy image for {name} in {args.folder_lq}')
        s = {
            'psnr': util.calculate_psnr(lq, gt, border=args.border),
            'ssim': util.calculate_ssim(lq, gt, border=args.border),
        }
        lq_y = util.bgr2ycbcr(lq.astype(np.float32) / 255.) * 255.
        gt_y = util.bgr2ycbcr(gt.astype(np.float32) / 255.) * 255.
        s['psnr_y'] = util.calculate_psnr(lq_y, gt_y, border=args.border)
        s['ssim_y'] = util.calculate_ssim(lq_y, gt_y, border=args.border)
        with torch.no_grad():
            s['lpips'] = loss_fn_alex(to_lpips_tensor(lq).to(device), to_lpips_tensor(gt).to(device)).item()
        per_image[name] = s
        for k, v in s.items():
            scores[k].append(v)
        print(f"{name:6s} PSNR {s['psnr']:.2f} dB  SSIM {s['ssim']:.4f}  LPIPS {s['lpips']:.4f}")

    average = {k: float(np.mean(v)) for k, v in scores.items()}
    print(f"Average PSNR {average['psnr']:.2f} dB  SSIM {average['ssim']:.4f}  LPIPS {average['lpips']:.4f}")
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'folder_lq': args.folder_lq, 'folder_gt': args.folder_gt, 'num_images': len(per_image),
                   'average': average, 'per_image': per_image}, f, indent=2)


if __name__ == '__main__':
    main()

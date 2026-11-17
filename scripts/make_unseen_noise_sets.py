"""Make two McM test sets with noise that none of the models in this repository was trained on.

  testset/McM/McM_speckle_024  speckle noise, I + n*I with n uniform, mean 0, variance 0.024
                               (MATLAB imnoise(I, 'speckle', 0.024), the level in testset/add_noise.m)
  testset/McM/McM_gaussian_50  colour Gaussian noise with standard deviation 50 on the 0-255 scale
                               (training used 15)

Both are drawn from fixed seeds, so running the script again writes the same files.

    python scripts/make_unseen_noise_sets.py
"""
import argparse
import glob
import os

import cv2
import numpy as np


def speckle(img, rng, var=0.024):
    n = np.sqrt(12 * var) * (rng.random(img.shape) - 0.5)  # uniform noise with mean 0 and variance var
    return img + n * img


def gaussian(img, rng, sigma=50):
    return img + rng.normal(0, sigma / 255., img.shape)


SETS = [('McM_speckle_024', speckle, 0), ('McM_gaussian_50', gaussian, 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', default='testset/McM/HR')
    parser.add_argument('--out_root', default='testset/McM')
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.gt, '*.tif')), key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    for name, fn, seed in SETS:
        rng = np.random.default_rng(seed)
        out_dir = os.path.join(args.out_root, name)
        os.makedirs(out_dir, exist_ok=True)
        for p in paths:
            img = cv2.imread(p, cv2.IMREAD_COLOR).astype(np.float64) / 255.
            noisy = np.clip(fn(img, rng), 0, 1)
            cv2.imwrite(os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + '.png'),
                        np.round(noisy * 255).astype(np.uint8))
        print(f'{name}: {len(paths)} images in {out_dir}')


if __name__ == '__main__':
    main()

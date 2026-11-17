"""Apply each extra training noise type to one clean patch and save the results side by side.

    python scripts/show_noise_types.py --image trainsets/train/0010.png --out docs/images/training_noise_types.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import utils_image as util  # noqa: E402

NOISES = [
    ('clean', None),
    ('impulse', util.add_impulse_noise),
    ('quantization', util.add_quantization_noise),
    ('thermal', util.add_thermal_noise),
    ('poisson', util.add_poisson_noise),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='trainsets/train/0010.png')
    parser.add_argument('--out', default='docs/images/training_noise_types.png')
    parser.add_argument('--crop', type=int, default=128, help='side of the square crop, in pixels')
    parser.add_argument('--top', type=int, default=100)
    parser.add_argument('--left', type=int, default=180)
    parser.add_argument('--zoom', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    img = util.imread_uint(args.image, 3)
    patch = img[args.top:args.top + args.crop, args.left:args.left + args.crop]
    clean = util.uint2single(patch)  # float32 in [0, 1], the range the training pipeline uses

    tiles = []
    for name, fn in NOISES:
        out = clean if fn is None else fn(clean)
        assert out.dtype == np.float32 and out.shape == clean.shape, name
        err = np.abs(out - clean)
        print(f'{name:13s} range [{out.min():.3f}, {out.max():.3f}]  mean {out.mean():.3f} '
              f'(clean {clean.mean():.3f})  mean |change| {err.mean() * 255:.2f}/255')
        if fn is not None:  # the same function on a uint8 image should stay uint8 in [0, 255]
            out8 = fn(patch)
            assert out8.dtype == np.uint8, name
        tile = util.single2uint(out)
        tile = cv2.resize(tile, None, fx=args.zoom, fy=args.zoom, interpolation=cv2.INTER_NEAREST)
        label = np.full((28, tile.shape[1], 3), 255, np.uint8)
        cv2.putText(label, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([label, tile], 0))
        tiles.append(np.full((tiles[-1].shape[0], 4, 3), 255, np.uint8))

    strip = np.concatenate(tiles[:-1], 1)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    util.imsave(strip, args.out)  # imsave expects RGB and writes BGR
    print('saved', args.out, strip.shape)


if __name__ == '__main__':
    main()

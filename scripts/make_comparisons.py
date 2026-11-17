"""Build the before-and-after images shown in the README.

For each chosen test image it saves
  - <name>_before_after.png: the 500x500 image, noisy on the left half and denoised on the right
  - <name>_crops.png: one zoomed crop from the noisy input, each model's output and the clean image

    python scripts/make_comparisons.py --images 9 11 18 --set noisy_images --out docs/images
"""
import argparse
import os

import cv2
import numpy as np

LABEL_H = 26


def label(img, text):
    bar = np.full((LABEL_H, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def tag(img, text, x, y):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + 6), (255, 255, 255), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', nargs='+', default=['9', '11', '18'])
    parser.add_argument('--set', default='noisy_images', help='noisy_images or McM_poisson_20')
    parser.add_argument('--gt', default='testset/McM/HR')
    parser.add_argument('--results', default='results/eval')
    parser.add_argument('--model', default='extra_noise_nomask', help='model shown in the before/after image')
    parser.add_argument('--crop', type=int, nargs=3, default=None, metavar=('TOP', 'LEFT', 'SIZE'),
                        help='crop for the zoomed comparison (default: centre 160x160)')
    parser.add_argument('--out', default='docs/images')
    args = parser.parse_args()

    lq_dir = 'noisy_images' if args.set == 'noisy_images' else os.path.join('testset/McM', args.set)
    columns = [
        ('Noisy input', None),
        ('Chen et al. pretrained', 'chen_masked'),
        ('Retrained, no mask', 'extra_noise_nomask'),
        ('Retrained, masked', 'extra_noise_progressive'),
        ('Clean', 'gt'),
    ]
    os.makedirs(args.out, exist_ok=True)
    for name in args.images:
        noisy = cv2.imread(os.path.join(lq_dir, name + '.png'))
        gt = cv2.imread(os.path.join(args.gt, name + '.tif'))
        outs = {}
        for _, key in columns[1:-1]:
            outs[key] = cv2.imread(os.path.join(args.results, key, args.set, f'{name}_SwinIR.png'))
            assert outs[key] is not None, (key, name)

        # before / after split
        h, w = noisy.shape[:2]
        split = noisy.copy()
        split[:, w // 2:] = outs[args.model][:, w // 2:]
        split[:, w // 2 - 1:w // 2 + 1] = 255
        tag(split, 'Noisy', 10, 24)
        tag(split, 'Denoised', w // 2 + 10, 24)
        cv2.imwrite(os.path.join(args.out, f'{args.set}_{name}_before_after.png'), split)

        # zoomed crops from every model
        if args.crop:
            top, left, size = args.crop
        else:
            size = 160
            top, left = (h - size) // 2, (w - size) // 2
        tiles = []
        for title, key in columns:
            img = noisy if key is None else gt if key == 'gt' else outs[key]
            crop = img[top:top + size, left:left + size]
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            tiles.append(label(crop, title))
            tiles.append(np.full((tiles[-1].shape[0], 4, 3), 255, np.uint8))
        cv2.imwrite(os.path.join(args.out, f'{args.set}_{name}_crops.png'), np.concatenate(tiles[:-1], 1))
        print('saved', name)


if __name__ == '__main__':
    main()

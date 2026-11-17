# Robust Image Denoising with Masked Training for Diverse Noise

A transformer image denoiser built on the masked-training method of Chen et al. ([CVPR 2023](https://arxiv.org/abs/2303.13132)). Their released model was trained on one kind of noise (Gaussian) and relies on masking to cope with other kinds. This project retrains the same network on a wider mix of noise (impulse, quantization, thermal and Poisson), with and without a masking schedule, and measures how each model handles Poisson noise and a heavier mixed noise.

<table>
<tr>
<td><img src="docs/images/noisy_images_11_before_after.png" width="260"></td>
<td><img src="docs/images/noisy_images_18_before_after.png" width="260"></td>
<td><img src="docs/images/noisy_images_9_before_after.png" width="260"></td>
</tr>
</table>

*Mixed-noise test images, noisy on the left half and denoised by the retrained model without masks on the right.*

## Results

Averages over the 18 McMaster (McM) test images (500 x 500 pixels), measured with `main_test_swinir.py` at seed 0 on an NVIDIA RTX 5070 Ti. Higher PSNR and SSIM are better; lower LPIPS is better.

| Model | Poisson PSNR | Poisson SSIM | Poisson LPIPS | Mixed PSNR | Mixed SSIM | Mixed LPIPS |
|---|---|---|---|---|---|---|
| Noisy input (no denoising) | 23.10 dB | 0.5379 | 0.3294 | 19.48 dB | 0.3023 | 0.5416 |
| Chen et al. masked model (`model_zoo/input_mask_80_90.pth`) | 30.13 dB | 0.7982 | **0.1076** | 26.85 dB | 0.6963 | 0.2490 |
| Chen et al. unmasked baseline (`model_zoo/baseline.pth`) | 28.03 dB | 0.6978 | 0.1815 | 22.27 dB | 0.4474 | 0.4276 |
| Retrained here, no masks (`trained_models/extra_noise_nomask.pth`) | **30.66 dB** | **0.8389** | 0.1162 | **28.23 dB** | **0.7517** | **0.2076** |
| Retrained here, progressive masking (`trained_models/extra_noise_progressive.pth`) | 28.26 dB | 0.7497 | 0.1715 | 26.60 dB | 0.6776 | 0.2916 |

- **Poisson**: `testset/McM/McM_poisson_20`, Poisson noise at twice the usual strength, from Chen et al.
- **Mixed**: `noisy_images/`, Gaussian (variance 0.01), Poisson and speckle (variance 0.01) noise stacked on the same images by `random_noise.py`.
- PSNR and SSIM are on RGB; luminance-only (Y) scores are in each run's `metrics.json`. LPIPS uses AlexNet features.

What the numbers show:

- **Training on more kinds of noise helped most.** The model retrained here without masks beats the authors' released masked model by 0.53 dB on Poisson noise (13 of 18 images) and by 1.37 dB on mixed noise (17 of 18 images), with higher SSIM on both. It trails on LPIPS for Poisson noise (0.1162 against 0.1076) and leads on LPIPS for mixed noise (0.2076 against 0.2490). It was trained on 68 images for 45 minutes on one GPU. The comparison is not a like-for-like test of method: Poisson noise is one of its four training noise types, while the authors' models saw only Gaussian noise (sigma 15, per their config files).
- **Masking helps a model that saw only Gaussian noise.** Chen et al.'s masked model beats their unmasked baseline by 2.10 dB on Poisson noise and 4.59 dB on mixed noise, which is the effect their paper reports.
- **Progressive masking did not help in this short run.** With everything else identical, masking the input and the attention tokens (90% at the start, 50% at the end) scored 2.40 dB lower on Poisson noise and 1.62 dB lower on mixed noise than the same run without masks. The run may simply be too short for masked training: it used 16,000 iterations on 68 images, while the authors' masked-model config schedules learning-rate drops between 150,000 and 400,000 iterations. This was one run per setting with one seed.

Zoomed crop from mixed-noise image 9:

<img src="docs/images/noisy_images_9_crops.png" width="820">

### Test-time attention mask

A model trained with attention masking also masks tokens when it is tested. Same images and seed, PSNR / SSIM:

| Attention mask at test | Chen et al. masked model, Poisson | Retrained masked model, Poisson | Retrained masked model, Mixed |
|---|---|---|---|
| Off | 15.04 dB / 0.5660 | 22.36 dB / 0.6498 | 22.07 dB / 0.5878 |
| 50% (setting chosen before testing for the retrained model) | | 28.26 dB / 0.7497 | 26.60 dB / 0.6776 |
| 65% | 29.94 dB / 0.7916 | | |
| 75% (the authors' setting) | 30.13 dB / 0.7982 | 28.50 dB / 0.7688 | 26.80 dB / 0.6828 |
| 85% | 29.80 dB / 0.7939 | | |

Both masked models break down with the mask switched off. For the retrained one, 75% at test scores 0.19-0.24 dB above the 50% it ended training at, which does not close the gap to the unmasked run.

## What this project adds

The masked-training method, the SwinIR network code, the training framework and the two pretrained models come from Chen et al. This repository adds:

- **Four extra training noise types** (`utils/utils_image.py`): impulse (salt and pepper, about 1% of values), quantization (16 levels), thermal (Gaussian, standard deviation 10 on the 0-255 scale) and Poisson (shot) noise. During training one of the four is picked at random for each 64 x 64 patch and added to the network's input only, on top of the Gaussian noise (sigma 15) of the original recipe; the target stays the clean patch.
- **Progressive masking** (`main_train_psnr.py`, `data/dataset_masked_denoising.py`): the share of input pixels and of attention tokens that are masked starts at a high ratio and moves linearly to a lower one over the run. The ratio the data and the network actually used is written to `train.log` and TensorBoard every 200 iterations (90% at iteration 200, 70% at 8,200 and 50% at 16,000 in the run above).
- **A mixed-noise test set** (`random_noise.py`, output in `noisy_images/`), drawn from a fixed seed. None of the models was trained on this combination or strength.
- **Mixed precision and switchable gradient checkpointing** (`train.use_amp` and `netG.use_checkpoint` in the options file), timed below.
- **Repeatable evaluation**: the random attention mask at test time, the training data loader and the noise generators are all seeded, and every test run writes its scores to `metrics.json`.
- **The two retrained models** in `trained_models/` (weights only, 3.3 MB each, written by `scripts/export_model.py`) with their options in `options/masked_denoising/` and training logs in `masked_denoising/extra_noise_*/train.log`.
- An earlier study of test-time attention-mask settings, in `project.ipynb`.

The four noise types on a training patch (`scripts/show_noise_types.py`):

<img src="docs/images/training_noise_types.png" width="820">

From Chen et al., unchanged: `model_zoo/` (the two pretrained models and their configs), `figs/` (figures from their paper), the McM test images and their Poisson-noise versions in `testset/McM/`, and most of `models/`, `data/` and `utils/`, which in turn come from [KAIR](https://github.com/cszn/KAIR) and [SwinIR](https://github.com/JingyunLiang/SwinIR).

## Training

Both retrained models use the same settings apart from masking:

| Setting | Value |
|---|---|
| Network | SwinIR, 4 x 6 transformer blocks, 60 channels, window 8 (same as Chen et al.'s models) |
| Training images | the 68 photos (481 x 321) in `trainsets/train`, each used 100 times per epoch as a random 64 x 64 patch, flipped or rotated |
| Noise | one of impulse, quantization, thermal or Poisson, then Gaussian with sigma 15 |
| Masking (masked run only) | input and attention mask ratio from 90% to 50% over the run; 50% attention mask at test |
| Batch and length | 16 patches per batch, 16,000 iterations |
| Optimizer | Adam, L1 loss, learning rate 2e-4, halved at 8,000, 12,000 and 14,400 iterations |
| Precision | mixed (float16 autocast with loss scaling) |
| Seed | 0 |
| Time | 45.9 min (masked) and 44.8 min (no masks) on an RTX 5070 Ti 16 GB, PyTorch 2.11 with CUDA 12.8 |

The results above use the final weights of each run; no checkpoint was picked by its test score.

### Training speed and memory

Measured with `scripts/benchmark_training.py`: 50 training iterations after 10 warm-up iterations on one fixed batch of 64 x 64 patches (data loading not included), RTX 5070 Ti.

| Setting | Batch 16: s/iteration | Batch 16: peak GPU memory | Batch 32: s/iteration | Batch 32: peak GPU memory |
|---|---|---|---|---|
| Float32 | 0.196 | 7,122 MB | 0.376 | 13,970 MB |
| Mixed precision | 0.166 | 6,331 MB | 0.300 | 12,624 MB |
| Mixed precision + gradient checkpointing | 0.216 | 918 MB | 0.400 | 1,775 MB |

Mixed precision took 15% (batch 16) and 20% (batch 32) off the time per iteration. Gradient checkpointing then cut peak memory by 85-86% at the cost of 30-33% more time per iteration than mixed precision alone. With both, batch 64 ran at 0.818 s per iteration in 3,485 MB; float32 and mixed precision alone were not run at batch 64. The training runs above used mixed precision without checkpointing.

## Setup

```bash
git clone https://github.com/goel-67/Robust-Image-Denoising-with-Masked-Training-for-Diverse-Noise.git
cd Robust-Image-Denoising-with-Masked-Training-for-Diverse-Noise
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU; skip for CPU only
pip install -r requirement.txt
```

Tested with Python 3.12 and PyTorch 2.11. The first test run downloads the AlexNet weights that LPIPS uses. Testing runs on the CPU when no GPU is found, but the random attention mask then comes from a different random stream, so masked models can score differently from the GPU numbers above.

## Testing

Denoise a folder and score it against the clean images; outputs and `metrics.json` go to `results/<name>`:

```bash
python main_test_swinir.py \
    --model_path trained_models/extra_noise_nomask.pth \
    --opt options/masked_denoising/extra_noise_nomask.json \
    --name eval/extra_noise_nomask/noisy_images \
    --folder_gt testset/McM/HR \
    --folder_lq noisy_images
```

| Model | `--model_path` | `--opt` |
|---|---|---|
| Retrained, no masks | `trained_models/extra_noise_nomask.pth` | `options/masked_denoising/extra_noise_nomask.json` |
| Retrained, progressive masking | `trained_models/extra_noise_progressive.pth` | `options/masked_denoising/extra_noise_progressive.json` |
| Chen et al. masked model | `model_zoo/input_mask_80_90.pth` | `model_zoo/input_mask_80_90.json` |
| Chen et al. unmasked baseline | `model_zoo/baseline.pth` | `model_zoo/baseline.json` |

Use `--folder_lq testset/McM/McM_poisson_20` for the Poisson set. `--seed` (default 0) fixes the attention mask and `--attn_mask_ratio` overrides its ratio (0 turns it off). `scripts/score_inputs.py` scores the noisy images themselves, and `scripts/make_comparisons.py` builds the comparison images above from the test outputs.

## Training your own model

```bash
python main_train_psnr.py --opt options/masked_denoising/extra_noise_progressive.json
python scripts/export_model.py masked_denoising/extra_noise_progressive/models/final_model.pth trained_models/my_model.pth
```

The options files set the training images (`datasets.train.dataroot_H`), batch size, number of iterations (`train.total_iter`), noise types (`datasets.train.noise_types`), the input mask (`if_mask`), the attention mask (`netG.use_mask`, `mask_ratio1`, `mask_ratio2`), the masking schedule (`train.initial_mask_ratio`, `final_mask_ratio`, `mask_schedule_steps`; leave them out for fixed ratios), mixed precision (`train.use_amp`) and gradient checkpointing (`netG.use_checkpoint`). To time the precision settings on your GPU:

```bash
python scripts/benchmark_training.py --batch 16 32
```

For several GPUs with `DistributedDataParallel`, list them in `gpu_ids` and run `torchrun --nproc_per_node=4 main_train_psnr.py --opt <options file> --dist`.

## Presentation

A narrated presentation of the project is included as [`Masked Image for Generalizable Deep Image Denoising.mp4`](Masked%20Image%20for%20Generalizable%20Deep%20Image%20Denoising.mp4) (about 5 minutes).

## Repository Layout

| Path | Contents |
|---|---|
| `main_test_swinir.py`, `main_train_psnr.py` | Test and training scripts |
| `models/`, `data/`, `utils/` | Network, dataset and helper code |
| `options/masked_denoising/` | Training options, including the two runs above |
| `trained_models/` | The two models trained here |
| `model_zoo/` | Pretrained models from Chen et al. (masked training and baseline) |
| `masked_denoising/extra_noise_*/train.log` | Training logs of the two runs above |
| `masked_denoising/input_80_90/` | Checkpoint, saved options and log of an earlier, shorter training run |
| `trainsets/train/` | 68 training images |
| `testset/McM/` | McM clean images and Poisson-noise versions |
| `noisy_images/` | Mixed-noise test images made by `random_noise.py` |
| `scripts/` | Benchmark, export, comparison and noise-strip scripts, plus data-preparation scripts from KAIR |
| `docs/images/` | Images in this README |
| `results/input_mask_80_90/` | Denoised outputs from the runs in `project.ipynb` |
| `figs/` | Figures from the paper by Chen et al. |

---
**Acknowledgements**
This project builds on the code and concepts from [Masked Image Training for Generalizable Deep Image Denoising](https://arxiv.org/abs/2303.13132) by Chen et al. (2023) and its [code](https://github.com/haoyuc/MaskedDenoising). We extend our gratitude to the authors for making their work accessible. That code base in turn includes code from [KAIR](https://github.com/cszn/KAIR) by Kai Zhang and [SwinIR](https://github.com/JingyunLiang/SwinIR) by Jingyun Liang, as noted in the file headers.

### References
```BibTex
@InProceedings{Chen_2023_CVPR,
    author    = {Chen, Haoyu and Gu, Jinjin and Liu, Yihao and Magid, Salma Abdel and Dong, Chao and Wang, Qiong and Pfister, Hanspeter and Zhu, Lei},
    title     = {Masked Image Training for Generalizable Deep Image Denoising},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2023},
    pages     = {1692-1703}
}
```

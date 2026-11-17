import os.path
import math
import argparse
import time
import random
import numpy as np
from collections import OrderedDict
import logging
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch

from utils import utils_logger
from utils import utils_image as util
from utils import utils_option as option
from utils.utils_dist import get_dist_info, init_dist

from data.select_dataset import define_Dataset
from models.select_model import define_Model
from models.network_swinir import WindowAttention

import lpips
from tensorboardX import SummaryWriter
from torchvision.utils import make_grid

'''
# --------------------------------------------
# Training code for MSRResNet with added noise types  # <-- Updated comment to reflect changes
# --------------------------------------------
# Kai Zhang (cskaizhang@gmail.com)
# github: https://github.com/cszn/KAIR
# --------------------------------------------
# https://github.com/xinntao/BasicSR
# --------------------------------------------
'''

# Use cuDNN and let it pick the fastest convolution kernels for the fixed training patch size
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

def im2tensor(image, imtype=np.uint8, cent=1., factor=255./2.):
    """
    Converts a numpy image to a PyTorch tensor.

    Args:
        image (numpy.ndarray): Input image.
        imtype (type): Desired data type.
        cent (float): Centroid for normalization.
        factor (float): Scaling factor.

    Returns:
        torch.Tensor: Converted tensor.
    """
    return torch.Tensor((image / factor - cent)
                        [:, :, :, np.newaxis].transpose((3, 2, 0, 1)))

def seed_worker(worker_id):
    """Seed numpy and random in each DataLoader worker from the seed torch gave that worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Added function `compute_current_ratio` to calculate the current mask ratio
def compute_current_ratio(current_step, total_steps, initial_ratio, final_ratio):
    """
    Compute the current mask ratio by moving linearly from initial_ratio to final_ratio.

    Args:
        current_step (int): Current training step.
        total_steps (int): Number of steps the schedule takes; it holds final_ratio after that.
        initial_ratio (float): Initial mask ratio.
        final_ratio (float): Final mask ratio.

    Returns:
        float: Current mask ratio.
    """
    progress = min(max(current_step / total_steps, 0.0), 1.0)
    return initial_ratio + (final_ratio - initial_ratio) * progress

def set_mask_ratios(model, train_set, ratio):
    """
    Set the input-mask ratio of the training data and the attention-mask ratio of every
    attention layer in the network to `ratio` percent.
    """
    if getattr(train_set, 'if_mask', False):
        train_set.set_mask_range(ratio, ratio)
    for module in model.get_bare_model(model.netG).modules():
        if isinstance(module, WindowAttention) and module.use_mask:
            module.mask_ratio1 = ratio
            module.mask_ratio2 = ratio

def attention_mask_ratios(model):
    """Return the (mask_ratio1, mask_ratio2) the network's first masked attention layer uses."""
    for module in model.get_bare_model(model.netG).modules():
        if isinstance(module, WindowAttention) and module.use_mask:
            return module.mask_ratio1, module.mask_ratio2
    return None

def main(json_path='options/train_msrresnet_psnr.json'):

    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default=json_path, help='Path to option JSON file.')
    parser.add_argument('--launcher', default='pytorch', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--dist', default=False, action='store_true', help='Use distributed training')  # <-- Added help description for distributed training
    parser.add_argument('--seed', type=int, default=None,
                        help='Override train.manual_seed; the run is saved under <task>_seed<N>')

    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt['dist'] = args.dist
    if args.seed is not None:
        opt['train']['manual_seed'] = args.seed
        opt['task'] = f"{opt['task']}_seed{args.seed}"
        path_task = os.path.join(opt['path']['root'], opt['task'])
        opt['path'].update(task=path_task, log=path_task, options=os.path.join(path_task, 'options'),
                           models=os.path.join(path_task, 'models'), images=os.path.join(path_task, 'images'))

    # Ensure noise types are defined in options  # <-- Added to ensure noise types exist
    if 'datasets' in opt and 'train' in opt['datasets']:
        opt['datasets']['train']['noise_types'] = opt['datasets']['train'].get('noise_types', ['impulse', 'quantization', 'thermal', 'poisson'])

    writer = SummaryWriter('./runs/' + opt['task'])

    # ----------------------------------------
    # Distributed settings
    # ----------------------------------------
    if opt['dist']:
        init_dist('pytorch')
    opt['rank'], opt['world_size'] = get_dist_info()

    if opt['rank'] == 0:
        util.mkdirs([path for key, path in opt['path'].items() if 'pretrained' not in key])

    # ----------------------------------------
    # Update opt
    # ----------------------------------------
    # Find last checkpoints
    init_iter_G, init_path_G = option.find_last_checkpoint(opt['path']['models'], net_type='G')
    init_iter_E, init_path_E = option.find_last_checkpoint(opt['path']['models'], net_type='E')
    opt['path']['pretrained_netG'] = init_path_G
    opt['path']['pretrained_netE'] = init_path_E
    init_iter_optimizerG, init_path_optimizerG = option.find_last_checkpoint(opt['path']['models'], net_type='optimizerG')
    opt['path']['pretrained_optimizerG'] = init_path_optimizerG
    current_step = max(init_iter_G, init_iter_E, init_iter_optimizerG)

    # Uncomment to start from step 0
    # current_step = 0  # <-- Comment added to indicate option to reset step

    border = opt['scale']

    # ----------------------------------------
    # Save opt to a '../option.json' file
    # ----------------------------------------
    if opt['rank'] == 0:
        option.save(opt)

    # ----------------------------------------
    # Return None for missing key
    # ----------------------------------------
    opt = option.dict_to_nonedict(opt)

    # ----------------------------------------
    # Configure logger
    # ----------------------------------------
    if opt['rank'] == 0:
        logger_name = 'train'
        utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
        logger = logging.getLogger(logger_name)
        logger.info(option.dict2str(opt))

    # ----------------------------------------
    # Seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    print('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    '''
    # ----------------------------------------
    # Step--2 (create dataloader)
    # ----------------------------------------
    '''

    # ----------------------------------------
    # 1) Create dataset
    # 2) Create dataloader for train and test
    # ----------------------------------------
    # The shuffle order and each worker's numpy/random state follow from the seed
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            if opt['rank'] == 0:
                logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            if opt['dist']:
                # Adjust batch size and number of workers based on number of GPUs
                train_sampler = DistributedSampler(train_set, shuffle=dataset_opt['dataloader_shuffle'])
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size']//opt['num_gpu'],
                                          shuffle=False,
                                          num_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'],
                                          drop_last=True,
                                          pin_memory=True,
                                          sampler=train_sampler,
                                          worker_init_fn=seed_worker,
                                          persistent_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'] > 0)
            else:
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size'],
                                          shuffle=dataset_opt['dataloader_shuffle'],
                                          num_workers=dataset_opt['dataloader_num_workers'],
                                          drop_last=True,
                                          pin_memory=True,
                                          worker_init_fn=seed_worker,
                                          generator=loader_generator,
                                          persistent_workers=dataset_opt['dataloader_num_workers'] > 0)

        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=1,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''

    # -------------------------------
    # Learning rate and dropout come from the options file
    # (train.G_optimizer_lr and netG.dropout_rate, which SwinIR uses as drop_rate)
    # -------------------------------
    if opt['rank'] == 0:
        logger.info(f"Training with learning rate: {opt['train']['G_optimizer_lr']} "
                    f"and dropout rate: {opt['netG']['dropout_rate'] or 0.0}")

    # Initialize model
    model = define_Model(opt)
    model.init_train()

    # Reset current_step for training  # <-- Added comment to indicate current step reset
    current_step = 0

    # Training length: train.total_iter iterations, or train.max_epochs passes over the data
    total_steps = opt['train']['total_iter']
    if total_steps is None:
        max_epochs = opt['train']['max_epochs'] or 1100
        total_steps = max_epochs * len(train_loader)

    if opt['rank'] == 0:
        logger.info(f'Total training iterations: {total_steps:,d} ({len(train_loader):,d} per epoch)')

    # -------------------------------
    # Progressive masking  # <-- Added mask ratio initialization section
    # The input-mask ratio (datasets.train mask1/mask2) and the attention-mask ratio
    # (netG mask_ratio1/mask_ratio2) both move linearly, in whole percent, from
    # train.initial_mask_ratio to train.final_mask_ratio over train.mask_schedule_steps
    # iterations (default: the whole run). Leave the two keys out to keep the ratios fixed.
    # -------------------------------
    initial_mask_ratio = opt['train']['initial_mask_ratio']
    final_mask_ratio = opt['train']['final_mask_ratio']
    use_mask_schedule = initial_mask_ratio is not None and final_mask_ratio is not None
    mask_schedule_steps = opt['train']['mask_schedule_steps'] or total_steps
    current_mask_ratio = None
    if use_mask_schedule:
        current_mask_ratio = int(round(initial_mask_ratio))
        set_mask_ratios(model, train_set, current_mask_ratio)  # before the workers start
        if opt['rank'] == 0:
            logger.info(f'Progressive masking: {initial_mask_ratio}% -> {final_mask_ratio}% '
                        f'over {mask_schedule_steps:,d} iterations')

    # ==================================================================
    loss_fn_alex = lpips.LPIPS(net='alex').cuda()
    best_PSNRY = 0
    best_step = 0    
    # ==================================================================

    epoch = 0
    train_start = time.time()
    interval_start = train_start
    while current_step < total_steps:
        if opt['dist']:
            train_loader.sampler.set_epoch(epoch)

        for i, train_data in enumerate(train_loader):
            current_step += 1

            # Move the mask ratios along the schedule  # <-- Added to set mask ratios
            if use_mask_schedule:
                mask_ratio = int(round(compute_current_ratio(
                    current_step, mask_schedule_steps, initial_mask_ratio, final_mask_ratio
                )))
                if mask_ratio != current_mask_ratio:
                    set_mask_ratios(model, train_set, mask_ratio)
                    current_mask_ratio = mask_ratio

            # Log the ratios this batch was made with and the ones the network reads  # <-- Added mask ratio logging
            if current_step % opt['train']['checkpoint_print'] == 0 and opt['rank'] == 0:
                ratio_msg = f'Current Step: {current_step}'
                if 'mask_range' in train_data:
                    batch_range = train_data['mask_range']
                    input_lo, input_hi = batch_range[:, 0].min().item(), batch_range[:, 1].max().item()
                    ratio_msg += f', input mask ratio in this batch: {input_lo}-{input_hi}%'
                    writer.add_scalar('mask_ratio/input', (input_lo + input_hi) / 2, global_step=current_step)
                attn_ratios = attention_mask_ratios(model)
                if attn_ratios is not None:
                    ratio_msg += f', attention mask ratio in the network: {attn_ratios[0]}-{attn_ratios[1]}%'
                    writer.add_scalar('mask_ratio/attention', (attn_ratios[0] + attn_ratios[1]) / 2,
                                      global_step=current_step)
                logger.info(ratio_msg)

            # -------------------------------
            # 1) Update learning rate
            # -------------------------------
            model.update_learning_rate(current_step)

            # -------------------------------
            # 2) Feed patch pairs
            # -------------------------------
            model.feed_data(train_data)

            # -------------------------------
            # 3) Optimize parameters
            # -------------------------------
            model.optimize_parameters(current_step)

            # -------------------------------
            # 4) Training information
            # -------------------------------
            if current_step % opt['train']['checkpoint_print'] == 0 and opt['rank'] == 0:
                logs = model.current_log()  # such as loss
                now = time.time()
                sec_per_iter = (now - interval_start) / opt['train']['checkpoint_print']
                interval_start = now
                message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}, {:.3f} s/iter> '.format(
                    epoch, current_step, model.current_learning_rate(), sec_per_iter
                )
                for k, v in logs.items():  # merge log information into message
                    message += '{:s}: {:.3e} '.format(k, v)
                    # Log to TensorBoard  # <-- Added detailed TensorBoard logging
                    writer.add_scalar('loss/' + k, v, global_step=current_step)

                logger.info(message)

            # -------------------------------
            # 5) Save model
            # -------------------------------
            if current_step % opt['train']['checkpoint_save'] == 0 and opt['rank'] == 0:
                logger.info(f'Saving the model at step {current_step}.')
                model.save(current_step)

            # -------------------------------
            # 6) Testing
            # -------------------------------
            if current_step % opt['train']['checkpoint_test'] == 0 and opt['rank'] == 0:
                avg_psnr = 0.0
                avg_ssim = 0.0
                avg_psnrY = 0.0
                avg_ssimY = 0.0
                avg_lpips = 0.0
                idx = 0
                save_list = []

                for test_data in test_loader:
                    idx += 1
                    image_name_ext = os.path.basename(test_data['L_path'][0])
                    img_name, ext = os.path.splitext(image_name_ext)

                    img_dir = os.path.join(opt['path']['images'], img_name)
                    util.mkdir(img_dir)

                    model.feed_data(test_data)
                    model.test()

                    visuals = model.current_visuals()
                    E_img = util.tensor2uint(visuals['E'])
                    H_img = util.tensor2uint(visuals['H'])

                    # -----------------------
                    # Save estimated image E
                    # -----------------------
                    save_img_path = os.path.join(img_dir, f'{img_name}_{current_step}.png')
                    util.imsave(E_img, save_img_path)

                    # -----------------------
                    # Calculate PSNR, SSIM, LPIPS
                    # -----------------------
                    current_psnr = util.calculate_psnr(E_img, H_img, border=border)
                    current_ssim = util.calculate_ssim(E_img, H_img, border=border)
                    current_lpips = loss_fn_alex(im2tensor(E_img).cuda(), im2tensor(H_img).cuda()).item()

                    # Convert to Y channel for PSNR_Y and SSIM_Y
                    if E_img.ndim == 3:  # RGB image
                        output_y = util.bgr2ycbcr(E_img.astype(np.float32) / 255.) * 255.
                        img_gt_y = util.bgr2ycbcr(H_img.astype(np.float32) / 255.) * 255.
                        psnr_y = util.calculate_psnr(output_y, img_gt_y, border=border)
                        ssim_y = util.calculate_ssim(output_y, img_gt_y, border=border)
                    else:
                        # If grayscale, Y channel is the image itself
                        psnr_y = current_psnr
                        ssim_y = current_ssim

                    # Aggregate results
                    avg_psnr += current_psnr
                    avg_ssim += current_ssim
                    avg_lpips += current_lpips
                    avg_psnrY += psnr_y
                    avg_ssimY += ssim_y

                    logger.info(
                        f'{idx:->4d}--> {image_name_ext:>20s} | PSNR: {current_psnr:<4.2f} dB; SSIM: {current_ssim:<5.4f}; '
                        f'PSNR_Y: {psnr_y:<4.2f} dB; SSIM_Y: {ssim_y:<5.4f}; LPIPS: {current_lpips:<5.4f}'
                    )

                    if img_name in opt['train']['save_image']:
                        logger.info(f'Saving test image: {img_name}')
                        save_list.append(util.uint2tensor3(E_img)[:, :512, :512])

                # Calculate averages
                avg_psnr /= idx
                avg_ssim /= idx
                avg_psnrY /= idx
                avg_ssimY /= idx
                avg_lpips /= idx

                if len(save_list) > 0 and current_step % opt['train']['checkpoint_save'] == 0 and opt['rank'] == 0:
                    save_images = make_grid(save_list, nrow=len(save_list))
                    writer.add_image("test", save_images, global_step=current_step)

                if avg_psnrY >= best_PSNRY:
                    best_step = current_step
                    best_PSNRY = avg_psnrY

                # Log average metrics
                logger.info(
                    f'<epoch:{epoch:3d}, iter:{current_step:8,d}, Average: PSNR: {avg_psnr:.2f} dB; SSIM: {avg_ssim:.4f}; '
                    f'PSNR_Y: {avg_psnrY:.2f} dB; SSIM_Y: {avg_ssimY:.4f}; LPIPS: {avg_lpips:.4f}>'
                )
                logger.info(f'--- Best PSNRY --->   iter:{best_step:8,d}, Average: PSNR_Y: {best_PSNRY:.2f} dB\n')

                # Log to TensorBoard
                writer.add_scalar('PSNRY', avg_psnrY, global_step=current_step)
                writer.add_scalar('SSIMY', avg_ssimY, global_step=current_step)
                writer.add_scalar('PSNR', avg_psnr, global_step=current_step)
                writer.add_scalar('SSIM', avg_ssim, global_step=current_step)
                writer.add_scalar('LPIPS', avg_lpips, global_step=current_step)

            if current_step >= total_steps:
                break
        epoch += 1

    # ----------------------------------------
    # Save the final model after training
    # ----------------------------------------
    if opt['rank'] == 0:
        logger.info(f'Training completed: {current_step:,d} iterations in '
                    f'{(time.time() - train_start) / 60:.1f} min. Saving the final model.')
        final_model_path = os.path.join(opt['path']['models'], 'final_model.pth')
        torch.save(model.netG.state_dict(), final_model_path)
        logger.info(f'Final model saved to {final_model_path}')

        final_optimizer_path = os.path.join(opt['path']['models'], 'final_optimizerG.pth')
        torch.save(model.G_optimizer.state_dict(), final_optimizer_path)
        logger.info(f'Final optimizer saved to {final_optimizer_path}')

    writer.close()

if __name__ == '__main__':
    main()

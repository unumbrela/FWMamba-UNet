"""
Multi-class segmentation training for FWMamba-UNet on Synapse and ACDC datasets.

Usage:
    python train_multiclass.py --dataset synapse --model vmunet
    python train_multiclass.py --dataset synapse --model fwvmunet
    python train_multiclass.py --dataset acdc --model vmunet
    python train_multiclass.py --dataset acdc --model fwvmunet
"""
import argparse
import math
import numpy as np
import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from datasets.dataset import Synapse_dataset, RandomGenerator
from engine_synapse import train_one_epoch, val_one_epoch

from models.vmunet.vmunet import VMUNet
from models.fwmamba.fwvmunet import FWVMUNet

import os
import sys
import time

from utils import *

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# Dataset configs
# ============================================================
DATASET_CONFIGS = {
    'synapse': {
        'num_classes': 9,
        'data_path': '../dataset/Synapse/train_npz/',
        'list_dir': '../dataset/Synapse/lists/lists_Synapse/',
        'volume_path': '../dataset/Synapse/test_vol_h5/',
        'input_size': 224,
        'z_spacing': 1,
        'val_interval': 100,
    },
    'acdc': {
        'num_classes': 4,
        'data_path': '../dataset/ACDC_processed/train_npz/',
        'list_dir': '../dataset/ACDC_processed/lists/',
        'volume_path': '../dataset/ACDC_processed/test_vol_h5/',
        'input_size': 224,
        'z_spacing': 1,
        'val_interval': 100,
    },
}


def main():
    parser = argparse.ArgumentParser(description='Multi-class segmentation training')
    parser.add_argument('--dataset', type=str, required=True, choices=['synapse', 'acdc'])
    parser.add_argument('--model', type=str, default='fwvmunet', choices=['vmunet', 'fwvmunet'])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    ds_cfg = DATASET_CONFIGS[args.dataset]
    num_classes = ds_cfg['num_classes']
    input_size = ds_cfg['input_size']

    # Experiment tag
    exp_tag = f'{args.model}_{args.dataset}'

    # Directories
    from datetime import datetime
    work_dir = f'results/{exp_tag}_{datetime.now().strftime("%m%d_%H%M")}/'
    checkpoint_dir = os.path.join(work_dir, 'checkpoints')
    outputs = os.path.join(work_dir, 'outputs')
    log_dir = os.path.join(work_dir, 'log')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)

    sys.path.append(work_dir)
    global logger
    logger = get_logger('train', log_dir)
    logger.info(f'=== {exp_tag}: {args.model} on {args.dataset} ===')

    set_seed(args.seed)
    torch.cuda.empty_cache()

    # ---- Dataset ----
    train_dataset = Synapse_dataset(
        base_dir=ds_cfg['data_path'],
        list_dir=ds_cfg['list_dir'],
        split='train',
        transform=transforms.Compose([RandomGenerator(output_size=[input_size, input_size])])
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, pin_memory=True, num_workers=0)

    val_dataset = Synapse_dataset(
        base_dir=ds_cfg['volume_path'],
        list_dir=ds_cfg['list_dir'],
        split='test_vol'
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            pin_memory=True, num_workers=0, drop_last=True)

    # ---- Model ----
    model_kwargs = {
        'num_classes': num_classes,
        'input_channels': 3,
        'depths': [2, 2, 2, 2],
        'depths_decoder': [2, 2, 2, 1],
        'drop_path_rate': 0.2,
        'load_ckpt_path': './pre_trained_weights/vmamba_small_e238_ema.pth',
    }

    if args.model == 'vmunet':
        model = VMUNet(**model_kwargs)
    elif args.model == 'fwvmunet':
        model = FWVMUNet(**model_kwargs)

    model.load_from()
    model = nn.DataParallel(model.cuda(), device_ids=[0], output_device=0)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f'Model params: {total_params:.2f}M')

    # ---- Loss, Optimizer, Scheduler ----
    criterion = CeDiceLoss(num_classes, [1, 1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=100, eta_min=1e-5)
    scaler = GradScaler()

    # ---- Config object for engine compatibility ----
    class Config:
        pass
    config = Config()
    config.work_dir = work_dir
    config.print_interval = 20
    config.val_interval = ds_cfg['val_interval']
    config.num_classes = num_classes
    config.input_size_h = input_size
    config.input_size_w = input_size
    config.z_spacing = ds_cfg['z_spacing']
    config.amp = False

    # ---- Training ----
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    if os.path.exists(resume_model):
        print('#----------Resuming----------#')
        ckpt = torch.load(resume_model, map_location='cpu')
        model.module.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        min_loss = ckpt['min_loss']
        min_epoch = ckpt['min_epoch']
        logger.info(f'Resumed from epoch {ckpt["epoch"]}, min_loss={min_loss:.4f}')

    print(f'#----------Training {exp_tag}----------#')
    for epoch in range(start_epoch, args.epochs + 1):
        torch.cuda.empty_cache()

        loss = train_one_epoch(
            train_loader, model, criterion, optimizer, scheduler,
            epoch, logger, config, scaler=scaler
        )

        if loss < min_loss:
            torch.save(model.module.state_dict(),
                       os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        if epoch % config.val_interval == 0:
            mean_dice, mean_hd95 = val_one_epoch(
                val_dataset, val_loader, model, epoch, logger, config,
                test_save_path=outputs, val_or_test=False
            )

        torch.save({
            'epoch': epoch,
            'min_loss': min_loss,
            'min_epoch': min_epoch,
            'loss': loss,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, os.path.join(checkpoint_dir, 'latest.pth'))

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing----------#')
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'),
                                 map_location='cpu')
        model.module.load_state_dict(best_weight)
        mean_dice, mean_hd95 = val_one_epoch(
            val_dataset, val_loader, model, args.epochs, logger, config,
            test_save_path=outputs, val_or_test=True
        )
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir,
                         f'best-epoch{min_epoch}-dice{mean_dice:.4f}-hd95{mean_hd95:.4f}.pth')
        )

    logger.info(f'=== {exp_tag} finished. Best epoch: {min_epoch} ===')


if __name__ == '__main__':
    main()

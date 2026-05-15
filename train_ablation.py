"""
Ablation study training script for FWMamba-UNet.

Usage:
    python train_ablation.py --exp <experiment_name>

Experiments:
    A  : VM-UNet      + BceDiceLoss          (baseline, already done)
    B  : FWMamba-UNet  + BceDiceLoss          (module effect only)
    C  : VM-UNet       + FWBceDiceLoss        (loss effect only)
    D  : FWMamba-UNet  + FWBceDiceLoss        (full, already done)
    B1 : FWMamba-UNet (no EAFF-Skip) + BceDiceLoss  (FW-Block only)
    B2 : VM-UNet + EAFF-Skip + BceDiceLoss          (EAFF-Skip only)
"""
import argparse
import torch
from torch.utils.data import DataLoader
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter

from models.vmunet.vmunet import VMUNet
from models.fwmamba.fwvmunet import FWVMUNet
from models.fwmamba.losses import FWBceDiceLoss

from engine import *
import os
import sys

from utils import *

import warnings
warnings.filterwarnings("ignore")


def get_experiment_config(exp_name):
    """Return (model_class, model_kwargs, criterion, exp_tag) for each experiment."""

    base_model_kwargs = {
        'num_classes': 1,
        'input_channels': 3,
        'depths': [2, 2, 2, 2],
        'depths_decoder': [2, 2, 2, 1],
        'drop_path_rate': 0.2,
        'load_ckpt_path': './pre_trained_weights/vmamba_small_e238_ema.pth',
    }

    bce_dice = BceDiceLoss(wb=1, wd=1)
    fw_loss = FWBceDiceLoss(wb=1, wd=1, lambda_edge=0.5, lambda_freq=0.1)
    fw_loss_light = FWBceDiceLoss(wb=1, wd=1, lambda_edge=0.1, lambda_freq=0.02)

    experiments = {
        'A':  (VMUNet,   base_model_kwargs, bce_dice,      'A_vmunet_bcedice'),
        'B':  (FWVMUNet, base_model_kwargs, bce_dice,      'B_fwmamba_bcedice'),
        'C':  (VMUNet,   base_model_kwargs, fw_loss,       'C_vmunet_fwloss'),
        'D':  (FWVMUNet, base_model_kwargs, fw_loss,       'D_fwmamba_fwloss'),
        'E':  (FWVMUNet, base_model_kwargs, fw_loss_light, 'E_fwmamba_fwloss_light'),
    }

    if exp_name not in experiments:
        raise ValueError(f"Unknown experiment: {exp_name}. Choose from: {list(experiments.keys())}")

    return experiments[exp_name]


def main():
    parser = argparse.ArgumentParser(description='FWMamba-UNet Ablation Study')
    parser.add_argument('--exp', type=str, required=True,
                        help='Experiment name: A, B, C, D, E')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    model_class, model_kwargs, criterion, exp_tag = get_experiment_config(args.exp)

    # Setup directories
    from datetime import datetime
    work_dir = f'results/ablation_{exp_tag}_{datetime.now().strftime("%m%d_%H%M")}/'
    checkpoint_dir = os.path.join(work_dir, 'checkpoints')
    outputs = os.path.join(work_dir, 'outputs')
    log_dir = os.path.join(work_dir, 'log')
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(outputs, exist_ok=True)

    # Logger and writer
    sys.path.append(work_dir)
    global logger, writer
    logger = get_logger('train', log_dir)
    writer = SummaryWriter(work_dir + 'summary')

    logger.info(f'=== Ablation Experiment: {args.exp} ({exp_tag}) ===')
    logger.info(f'Model: {model_class.__name__}, Loss: {criterion.__class__.__name__}')

    # GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_seed(args.seed)
    torch.cuda.empty_cache()

    # Dataset (reuse ISIC18 config transforms)
    from torchvision import transforms
    datasets_name = 'isic18'
    data_path = '../dataset/isic2018/'

    train_transformer = transforms.Compose([
        myNormalize(datasets_name, train=True),
        myToTensor(),
        myRandomHorizontalFlip(p=0.5),
        myRandomVerticalFlip(p=0.5),
        myRandomRotation(p=0.5, degree=[0, 360]),
        myResize(256, 256)
    ])
    test_transformer = transforms.Compose([
        myNormalize(datasets_name, train=False),
        myToTensor(),
        myResize(256, 256)
    ])

    # Build a simple config-like object for engine compatibility
    class Config:
        pass
    config = Config()
    config.work_dir = work_dir
    config.train_transformer = train_transformer
    config.test_transformer = test_transformer
    config.datasets = datasets_name
    config.print_interval = 20
    config.val_interval = 30
    config.save_interval = 100
    config.threshold = 0.5

    train_dataset = NPY_datasets(data_path, config, train=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, pin_memory=True, num_workers=0)
    val_dataset = NPY_datasets(data_path, config, train=False)
    val_loader = DataLoader(val_dataset, batch_size=1,
                            shuffle=False, pin_memory=True,
                            num_workers=0, drop_last=True)

    # Model
    print(f'#----------Building {model_class.__name__}----------#')
    model = model_class(**model_kwargs)
    model.load_from()
    model = model.cuda()

    cal_params_flops(model, 256, logger)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=50, eta_min=1e-5)

    # Training loop
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    resume_model = os.path.join(checkpoint_dir, 'latest.pth')
    if os.path.exists(resume_model):
        print('#----------Resuming----------#')
        ckpt = torch.load(resume_model, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        min_loss = ckpt['min_loss']
        min_epoch = ckpt['min_epoch']
        logger.info(f'Resumed from epoch {ckpt["epoch"]}, min_loss={min_loss:.4f}')

    step = 0
    print(f'#----------Training {exp_tag}----------#')
    for epoch in range(start_epoch, args.epochs + 1):
        torch.cuda.empty_cache()

        step = train_one_epoch(
            train_loader, model, criterion, optimizer, scheduler,
            epoch, step, logger, config, writer
        )

        loss = val_one_epoch(
            val_loader, model, criterion, epoch, logger, config
        )

        if loss < min_loss:
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pth'))
            min_loss = loss
            min_epoch = epoch

        torch.save({
            'epoch': epoch,
            'min_loss': min_loss,
            'min_epoch': min_epoch,
            'loss': loss,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, os.path.join(checkpoint_dir, 'latest.pth'))

    if os.path.exists(os.path.join(checkpoint_dir, 'best.pth')):
        print('#----------Testing----------#')
        best_weight = torch.load(os.path.join(checkpoint_dir, 'best.pth'),
                                 map_location='cpu')
        model.load_state_dict(best_weight)
        loss = test_one_epoch(val_loader, model, criterion, logger, config)
        os.rename(
            os.path.join(checkpoint_dir, 'best.pth'),
            os.path.join(checkpoint_dir, f'best-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        )

    logger.info(f'=== Experiment {args.exp} finished. Best epoch: {min_epoch}, Best loss: {min_loss:.4f} ===')


if __name__ == '__main__':
    main()

# FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet for Medical Image Segmentation

Official PyTorch implementation of "FWMamba-UNet: Frequency-Wavelet Enhanced
Mamba UNet for Medical Image Segmentation".

This project builds on [VM-UNet](https://github.com/JCruan519/VM-UNet) and adds
frequency-wavelet enhancement for medical image segmentation.

## Model Architecture

![FWMamba-UNet model architecture](assets/framework3.jpg)

## Abstract

Mamba-based architectures have shown promise in medical image segmentation, but
their low-frequency bias can produce blurry boundary predictions. FWMamba-UNet
compensates for this limitation from the frequency domain perspective with three
components:

1. FW-Mamba Block: DWT decomposition inside Mamba blocks with learnable
   frequency-band weights.
2. EAFF-Skip: edge-aware frequency fusion skip connections for boundary detail.
3. Frequency-aware composite loss: BCE/Dice supervision with edge and frequency
   consistency terms.

The code supports experiments on ISIC 2018, Synapse, and ACDC.

## Environment

```bash
conda create -n fwmamba python=3.8
conda activate fwmamba
pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install packaging timm==0.4.12 pytest chardet yacs termcolor submitit tensorboardX
pip install triton==2.0.0 causal_conv1d==1.0.0 mamba_ssm==1.0.1
pip install scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy nibabel tqdm
```

## Dataset Layout

Place datasets outside this repository under `../dataset/`.

```text
../dataset/isic2018/
  train/images
  train/masks
  val/images
  val/masks

../dataset/Synapse/
  lists/lists_Synapse/
  train_npz/
  test_vol_h5/

../dataset/ACDC/
  training/
```

For ACDC, convert the original NIfTI files into the Synapse-compatible format:

```bash
python preprocess_acdc.py
```

The processed ACDC files are written to `../dataset/ACDC_processed/`.

## Pretrained Weights

Download the pretrained VMamba weights and place them under:

```text
pre_trained_weights/vmamba_small_e238_ema.pth
pre_trained_weights/vmamba_tiny_e292.pth
```

Large model weights, checkpoints, datasets, and training outputs are intentionally
not tracked in Git.

## Training

Train FWMamba-UNet on ISIC 2018:

```bash
python train_fw.py
```

Run ablation experiments:

```bash
python train_ablation.py --exp B
python train_ablation.py --exp E
```

Train multi-class segmentation on Synapse or ACDC:

```bash
python train_multiclass.py --dataset synapse --model fwvmunet
python train_multiclass.py --dataset acdc --model fwvmunet
```

The original VM-UNet training entry points are still available:

```bash
python train.py
python train_synapse.py
```

## Outputs

Training outputs are saved under `results/`. Checkpoints are saved in each run's
`checkpoints/` directory.

## Citation

```bibtex
@inproceedings{fwmamba_unet_2026,
  title     = {FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet for Medical Image Segmentation},
  booktitle = {Proceedings of the 22nd International Conference on Intelligent Computing (ICIC 2026)},
  publisher = {Springer},
  series    = {Lecture Notes in Computer Science},
  year      = {2026}
}
```

## Acknowledgements

This work builds upon VM-UNet, VMamba, and Swin-Unet. We thank the authors for
their open-source implementations.

## License

This project follows the upstream VM-UNet license unless otherwise specified.

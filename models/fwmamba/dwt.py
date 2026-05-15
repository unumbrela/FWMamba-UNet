"""
Discrete Wavelet Transform (DWT) and Inverse DWT using Haar wavelet.
Implemented as fixed convolution kernels for GPU-friendly computation.
No dependency on PyWavelets - pure PyTorch implementation.
Handles odd spatial dimensions via reflect padding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DWT2D(nn.Module):
    """2D Discrete Wavelet Transform using Haar wavelet.

    Decomposes input into 4 subbands:
    - LL: low-frequency approximation (global structure)
    - LH: horizontal high-frequency (horizontal edges)
    - HL: vertical high-frequency (vertical edges)
    - HH: diagonal high-frequency (diagonal edges)

    Input:  (B, C, H, W)
    Output: LL, LH, HL, HH each (B, C, ceil(H/2), ceil(W/2))
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape

        # Pad to even dimensions if needed
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        _, _, Hp, Wp = x.shape
        x = x.reshape(B, C, Hp // 2, 2, Wp // 2, 2)

        x00 = x[:, :, :, 0, :, 0]
        x01 = x[:, :, :, 0, :, 1]
        x10 = x[:, :, :, 1, :, 0]
        x11 = x[:, :, :, 1, :, 1]

        ll = (x00 + x01 + x10 + x11) / 2.0
        lh = (-x00 - x01 + x10 + x11) / 2.0
        hl = (-x00 + x01 - x10 + x11) / 2.0
        hh = (x00 - x01 - x10 + x11) / 2.0

        return ll, lh, hl, hh


class IDWT2D(nn.Module):
    """2D Inverse Discrete Wavelet Transform using Haar wavelet.

    Reconstructs signal from 4 subbands.
    Input:  LL, LH, HL, HH each (B, C, H2, W2)
    Output: (B, C, H2*2, W2*2)

    Note: If original input had odd dims, caller should crop the output.
    """
    def __init__(self):
        super().__init__()

    def forward(self, ll, lh, hl, hh):
        B, C, H2, W2 = ll.shape

        x00 = (ll - lh - hl + hh) / 2.0
        x01 = (ll - lh + hl - hh) / 2.0
        x10 = (ll + lh - hl - hh) / 2.0
        x11 = (ll + lh + hl + hh) / 2.0

        out = torch.zeros(B, C, H2 * 2, W2 * 2, device=ll.device, dtype=ll.dtype)
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11

        return out

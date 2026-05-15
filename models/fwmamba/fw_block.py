"""
Frequency-Wavelet Enhanced Mamba Blocks.

FWVSSBlock: Replaces VSSBlock with parallel frequency-wavelet branch
            to compensate Mamba's high-frequency bias.

EAFFSkip:   Edge-Aware Frequency Fusion Skip Connection.
"""
import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import DropPath

from models.vmunet.vmamba import SS2D
from .dwt import DWT2D, IDWT2D


class FreqWaveletBranch(nn.Module):
    """Frequency-Wavelet Enhancement Branch (Lightweight).

    Decomposes features via DWT, enhances high-frequency components
    with depthwise convolutions, and reconstructs with learnable weights.

    Input:  (B, C, H, W)
    Output: (B, C, H, W)
    """
    def __init__(self, dim):
        super().__init__()
        self.dwt = DWT2D()
        self.idwt = IDWT2D()

        # Lightweight high-freq enhancement: depthwise conv on each band separately
        # Process each high-freq band with its own depthwise conv (no expensive pointwise)
        self.high_refine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )

        # Learnable frequency band weights: GAP -> small MLP -> 2 scalars
        self.freq_weight_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(dim, max(dim // 8, 4)),
            nn.GELU(),
            nn.Linear(max(dim // 8, 4), 2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # DWT decomposition
        ll, lh, hl, hh = self.dwt(x)

        # Enhance high-frequency bands with shared depthwise conv
        lh = lh + self.high_refine(lh)
        hl = hl + self.high_refine(hl)
        hh = hh + self.high_refine(hh)

        # Compute adaptive frequency weights
        weights = self.freq_weight_mlp(x)  # (B, 2)
        alpha_low = weights[:, 0:1].unsqueeze(-1).unsqueeze(-1)
        alpha_high = weights[:, 1:2].unsqueeze(-1).unsqueeze(-1)

        # Weighted reconstruction via IDWT
        f_freq = self.idwt(alpha_low * ll, alpha_high * lh,
                           alpha_high * hl, alpha_high * hh)

        # Crop back to original size (in case DWT padded odd dims)
        f_freq = f_freq[:, :, :H, :W]
        return f_freq


class FWVSSBlock(nn.Module):
    """Frequency-Wavelet Enhanced VSS Block.

    Parallel branches:
    - Branch 1: Standard SS2D (Mamba) for global semantic modeling (low-freq)
    - Branch 2: DWT-based frequency branch for high-freq detail enhancement
    - Fusion:   F_out = Input + DropPath(F_mamba + beta * F_freq)

    Input/Output: (B, H, W, C)
    """
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs,
    ):
        super().__init__()
        # Branch 1: Standard Mamba
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(
            d_model=hidden_dim, dropout=attn_drop_rate,
            d_state=d_state, **kwargs
        )

        # Branch 2: Frequency-Wavelet
        self.freq_branch = FreqWaveletBranch(hidden_dim)

        # Learnable fusion weight (initialized small so freq branch starts gentle)
        self.beta = nn.Parameter(torch.tensor(0.1))

        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        # Branch 1: Mamba
        f_mamba = self.self_attention(self.ln_1(input))  # (B, H, W, C)

        # Branch 2: Frequency-Wavelet
        x_bchw = input.permute(0, 3, 1, 2).contiguous()
        f_freq_bchw = self.freq_branch(x_bchw)
        f_freq = f_freq_bchw.permute(0, 2, 3, 1).contiguous()

        # Fusion
        x = input + self.drop_path(f_mamba + self.beta * f_freq)
        return x


class EAFFSkip(nn.Module):
    """Edge-Aware Frequency Fusion Skip Connection (Lightweight).

    Uses DWT to extract high-frequency (edge) information from encoder features,
    generates a spatial edge attention map, and applies edge-aware fusion.

    Input:  encoder features (B, H, W, C), decoder features (B, H, W, C)
    Output: fused features (B, H, W, C)
    """
    def __init__(self, dim):
        super().__init__()
        self.dwt = DWT2D()

        # Lightweight: reduce 3 high-freq bands to 1 channel via 1x1 conv,
        # then generate spatial attention
        self.edge_gate = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1, groups=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, enc_feat, dec_feat):
        enc_bchw = enc_feat.permute(0, 3, 1, 2).contiguous()

        # DWT to get high-frequency bands
        _, lh, hl, hh = self.dwt(enc_bchw)

        # Generate edge attention
        high_cat = torch.cat([lh, hl, hh], dim=1)  # (B, 3C, H/2, W/2)
        edge_attn = self.edge_gate(high_cat)  # (B, C, H/2, W/2)

        # Upsample to match spatial size
        edge_attn = nn.functional.interpolate(
            edge_attn, size=(enc_feat.shape[1], enc_feat.shape[2]),
            mode='bilinear', align_corners=False
        )
        edge_attn = edge_attn.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)

        # Edge-aware fusion
        fused = dec_feat + enc_feat + edge_attn * enc_feat
        return fused

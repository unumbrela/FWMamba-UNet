"""
FWMamba-UNet: Frequency-Wavelet Enhanced Mamba UNet.

Based on VM-UNet (VSSM), replaces VSSBlock with FWVSSBlock
and adds Edge-Aware Frequency Fusion Skip Connections.
"""
import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, trunc_normal_

from models.vmunet.vmamba import (
    PatchEmbed2D, PatchMerging2D, PatchExpand2D, Final_PatchExpand2D,
)
from .fw_block import FWVSSBlock, EAFFSkip


class FWVSSLayer(nn.Module):
    """Encoder stage with FWVSSBlocks."""
    def __init__(
        self, dim, depth, attn_drop=0., drop_path=0.,
        norm_layer=nn.LayerNorm, downsample=None,
        use_checkpoint=False, d_state=16, **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            FWVSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)
        ])

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class FWVSSLayer_up(nn.Module):
    """Decoder stage with FWVSSBlocks."""
    def __init__(
        self, dim, depth, attn_drop=0., drop_path=0.,
        norm_layer=nn.LayerNorm, upsample=None,
        use_checkpoint=False, d_state=16, **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            FWVSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)
        ])

        if upsample is not None:
            self.upsample = upsample(dim=dim, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        if self.upsample is not None:
            x = self.upsample(x)
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        return x


class FWVSSM(nn.Module):
    """FWMamba-UNet backbone: U-Net with FWVSSBlocks and EAFF-Skip connections."""

    def __init__(
        self, patch_size=4, in_chans=3, num_classes=1000,
        depths=[2, 2, 9, 2], depths_decoder=[2, 9, 2, 2],
        dims=[96, 192, 384, 768], dims_decoder=[768, 384, 192, 96],
        d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
        norm_layer=nn.LayerNorm, patch_norm=True,
        use_checkpoint=False, **kwargs
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims

        # Patch embedding
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, in_chans=in_chans,
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )

        self.ape = False
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # Encoder layers (FWVSSLayers)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = FWVSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        # Decoder layers (FWVSSLayers_up)
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = FWVSSLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers_up.append(layer)

        # EAFF-Skip connections (one for each decoder stage that uses skip)
        # Decoder stages 1,2,3 use skip connections (stage 0 = bottleneck, no skip)
        # Skip dims match encoder dims at each level:
        #   inx=1: skip_list[-1] has dim=dims[-1] (768)
        #   inx=2: skip_list[-2] has dim=dims[-2] (384)
        #   inx=3: skip_list[-3] has dim=dims[-3] (192)
        skip_dims = [dims[-(i)] for i in range(1, self.num_layers)]
        self.eaff_skips = nn.ModuleList([
            EAFFSkip(d) for d in skip_dims
        ])

        # Final output
        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4, norm_layer=norm_layer)
        self.final_conv = nn.Conv2d(dims_decoder[-1] // 4, num_classes, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        skip_list = []
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for layer in self.layers:
            skip_list.append(x)
            x = layer(x)
        return x, skip_list

    def forward_features_up(self, x, skip_list):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                # EAFF-Skip: edge-aware fusion instead of simple addition
                skip = skip_list[-inx]
                x = self.eaff_skips[inx - 1](skip, x)
                x = layer_up(x)
        return x

    def forward_final(self, x):
        x = self.final_up(x)
        x = x.permute(0, 3, 1, 2)
        x = self.final_conv(x)
        return x

    def forward(self, x):
        x, skip_list = self.forward_features(x)
        x = self.forward_features_up(x, skip_list)
        x = self.forward_final(x)
        return x

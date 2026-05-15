"""
Frequency-aware composite loss for FWMamba-UNet.

L_total = L_bce + L_dice + lambda_edge * L_edge + lambda_freq * L_freq

- L_edge: Edge-region weighted Dice loss (Sobel-extracted boundary)
- L_freq: Frequency domain consistency loss (FFT high-freq L1)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdgeExtractor(nn.Module):
    """Extract edge maps from masks using Sobel operator."""
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x):
        """
        Args:
            x: (B, 1, H, W) binary mask or prediction
        Returns:
            (B, 1, H, W) edge magnitude map
        """
        edge_x = F.conv2d(x, self.sobel_x.to(x.device), padding=1)
        edge_y = F.conv2d(x, self.sobel_y.to(x.device), padding=1)
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-8)
        return edge


class EdgeDiceLoss(nn.Module):
    """Dice loss weighted by edge regions.

    Computes Dice loss with higher weight on boundary pixels.
    """
    def __init__(self, edge_weight=3.0, dilate_kernel=5):
        super().__init__()
        self.edge_extractor = SobelEdgeExtractor()
        self.edge_weight = edge_weight
        self.dilate_kernel = dilate_kernel

    def forward(self, pred, target):
        """
        Args:
            pred:   (B, 1, H, W) sigmoid predictions
            target: (B, 1, H, W) binary ground truth
        """
        # Extract and dilate edge from GT
        edge = self.edge_extractor(target)
        edge = (edge > 0.1).float()
        if self.dilate_kernel > 1:
            edge = F.max_pool2d(edge, self.dilate_kernel, stride=1,
                                padding=self.dilate_kernel // 2)

        # Weight map: edge regions get higher weight
        weight_map = 1.0 + (self.edge_weight - 1.0) * edge

        # Weighted Dice
        pred_flat = (pred * weight_map).view(pred.size(0), -1)
        target_flat = (target * weight_map).view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(1)
        dice = (2 * intersection + 1) / (pred_flat.sum(1) + target_flat.sum(1) + 1)

        return 1 - dice.mean()


class FreqLoss(nn.Module):
    """Frequency domain consistency loss.

    Penalizes differences in high-frequency components between
    prediction and ground truth using FFT.
    """
    def __init__(self, high_freq_ratio=0.5):
        super().__init__()
        self.high_freq_ratio = high_freq_ratio

    def forward(self, pred, target):
        """
        Args:
            pred:   (B, 1, H, W) sigmoid predictions
            target: (B, 1, H, W) binary ground truth
        """
        # FFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')

        # Create high-frequency mask
        _, _, H, W_freq = pred_fft.shape
        mask = torch.zeros(1, 1, H, W_freq, device=pred.device)
        # High frequencies are away from the center
        h_cut = int(H * (1 - self.high_freq_ratio) / 2)
        w_cut = int(W_freq * (1 - self.high_freq_ratio))
        mask[:, :, :h_cut, :] = 1.0
        mask[:, :, -h_cut:, :] = 1.0
        mask[:, :, :, w_cut:] = 1.0

        # L1 distance of high-frequency components
        diff = torch.abs(pred_fft - target_fft) * mask
        loss = diff.mean()

        return loss


class FWBceDiceLoss(nn.Module):
    """Full composite loss for FWMamba-UNet.

    L = L_bce + L_dice + lambda_edge * L_edge + lambda_freq * L_freq
    """
    def __init__(self, wb=1, wd=1, lambda_edge=0.5, lambda_freq=0.1):
        super().__init__()
        self.bce = nn.BCELoss()
        self.wb = wb
        self.wd = wd
        self.lambda_edge = lambda_edge
        self.lambda_freq = lambda_freq

        self.edge_loss = EdgeDiceLoss(edge_weight=3.0, dilate_kernel=5)
        self.freq_loss = FreqLoss(high_freq_ratio=0.5)

    def _dice_loss(self, pred, target):
        smooth = 1
        size = pred.size(0)
        pred_flat = pred.view(size, -1)
        target_flat = target.view(size, -1)
        intersection = pred_flat * target_flat
        dice_score = (2 * intersection.sum(1) + smooth) / \
                     (pred_flat.sum(1) + target_flat.sum(1) + smooth)
        return 1 - dice_score.sum() / size

    def forward(self, pred, target):
        bce_loss = self.bce(pred.view(pred.size(0), -1),
                            target.view(target.size(0), -1))
        dice_loss = self._dice_loss(pred, target)
        edge_loss = self.edge_loss(pred, target)
        freq_loss = self.freq_loss(pred, target)

        loss = (self.wb * bce_loss + self.wd * dice_loss
                + self.lambda_edge * edge_loss
                + self.lambda_freq * freq_loss)
        return loss

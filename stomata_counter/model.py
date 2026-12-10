"""U-Net with a ResNet-34 encoder that predicts a stomata centre heatmap."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class StomataNet(nn.Module):
    """Input: (B, 1, H, W) normalised grey image, H and W multiples of 32.
    Output: (B, 1, H, W) logits of the centre heatmap."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        # collapse RGB filters into a single grey channel
        w = r.conv1.weight.data.sum(1, keepdim=True)
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 7, 2, 3, bias=False), r.bn1, r.relu)
        self.stem[0].weight.data.copy_(w)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = _Up(512, 256, 256)
        self.up3 = _Up(256, 128, 128)
        self.up2 = _Up(128, 64, 64)
        self.up1 = _Up(64, 64, 32)
        self.full = nn.Sequential(nn.Conv2d(32 + 1, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)  # start with "no stoma anywhere"

    def forward(self, x):
        s0 = self.stem(x)            # 1/2
        s1 = self.l1(self.pool(s0))  # 1/4
        s2 = self.l2(s1)             # 1/8
        s3 = self.l3(s2)             # 1/16
        s4 = self.l4(s3)             # 1/32
        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = self.full(torch.cat([d, x], 1))
        return self.head(d)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet-style penalty-reduced focal loss on Gaussian heatmaps."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.99).float()
    neg = 1.0 - pos
    pos_loss = -torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = -torch.log(1 - p) * p ** alpha * (1 - target) ** beta * neg
    n_pos = pos.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / n_pos

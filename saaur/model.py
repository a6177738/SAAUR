# -*- coding: utf-8 -*-
"""RPI-inspired four-source interaction model with ResNet34 U-Net segmentation.

Adaptation, not architectural reproduction of the original ResFCN RPI-Net.
Keeps (1) image-pseudo interaction, (2) pseudo-pseudo interaction,
(3) per-source learned uncertainty and (4) four-source uncertainty-weighted BCE.
Attention is computed at 14x14 for manageable memory on Windows GPUs.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.layers(x)


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.refine = ConvBlock(cin + cskip, cout)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat((x, skip), dim=1))


class TokenCrossAttention(nn.Module):
    """Cross-attention between equal-resolution spatial feature maps."""
    def __init__(self, channels=64, key_dim=32):
        super().__init__()
        self.query = nn.Conv2d(channels, key_dim, 1, bias=False)
        self.key = nn.Conv2d(channels, key_dim, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = key_dim ** -0.5

    def forward(self, query_feature, context_feature):
        b, c, h, w = query_feature.shape
        q = self.query(query_feature).flatten(2).transpose(1, 2)
        k = self.key(context_feature).flatten(2)
        v = self.value(context_feature).flatten(2).transpose(1, 2)
        weights = torch.bmm(q.float(), k.float()) * self.scale
        weights = torch.softmax(weights, dim=-1).to(dtype=v.dtype)
        out = torch.bmm(weights, v).transpose(1, 2).reshape(b, c, h, w)
        return self.proj(out)


class FourSourceInteraction(nn.Module):
    """Image-pseudo and cross-pseudo interactions with four uncertainty heads."""
    def __init__(self, image_channels=256, width=64, attention_size=14):
        super().__init__()
        self.attention_size = int(attention_size)
        self.image_proj = nn.Sequential(
            nn.Conv2d(image_channels, width, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        )
        self.pseudo_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        )
        self.image_pseudo_attention = TokenCrossAttention(width)
        self.pseudo_pseudo_attention = TokenCrossAttention(width)
        self.uncertainty_head = nn.Sequential(
            ConvBlock(width * 2, width),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, image_feature, pseudo):
        if pseudo.ndim != 4 or pseudo.shape[1] != 4:
            raise ValueError("FourSourceInteraction requires four maps [B,4,H,W].")
        size = (self.attention_size, self.attention_size)
        image_feature = self.image_proj(
            F.adaptive_avg_pool2d(image_feature, size)
        )
        sources = [
            self.pseudo_encoder(
                F.interpolate(pseudo[:, i:i+1], size=size, mode="bilinear", align_corners=False)
            ) for i in range(4)
        ]
        image_interactions = [
            src + self.image_pseudo_attention(src, image_feature)
            for src in sources
        ]
        results = []
        for i in range(4):
            # Directed cross-source attention, aggregated over three neighbors.
            interactions = [
                self.pseudo_pseudo_attention(image_interactions[i], image_interactions[j])
                for j in range(4) if j != i
            ]
            fused = image_interactions[i] + torch.stack(interactions).mean(dim=0)
            combined = torch.cat((image_interactions[i], fused), dim=1)
            uncertainty_raw = self.uncertainty_head(combined)
            results.append(uncertainty_raw)
        return torch.cat(results, dim=1)


class RPIResUNet34(nn.Module):
    """Image-only segmentation output plus four pseudo-dependent uncertainty maps."""
    def __init__(self, pretrained=True, attention_size=14):
        super().__init__()
        encoder = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 96)
        self.up1 = UpBlock(96, 64, 64)
        self.refine = ConvBlock(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

        self.interaction = FourSourceInteraction(
            image_channels=256, width=64, attention_size=attention_size
        )

    def forward(self, image, pseudo=None):
        size = image.shape[-2:]
        stem = self.relu(self.bn1(self.conv1(image)))
        s1 = self.layer1(self.maxpool(stem))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        bottleneck = self.layer4(s3)

        d4 = self.up4(bottleneck, s3)
        d3 = self.up3(d4, s2)
        d2 = self.up2(d3, s1)
        d1 = self.up1(d2, stem)
        logits = self.head(self.refine(
            F.interpolate(d1, size=size, mode="bilinear", align_corners=False)
        ))
        outputs = {"logits": logits}
        if pseudo is not None:
            uncertainty = self.interaction(s3, pseudo)
            uncertainty = F.interpolate(
                uncertainty, size=size, mode="bilinear", align_corners=False
            )
            outputs["uncertainty_raw"] = uncertainty
        return outputs

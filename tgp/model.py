"""Trainable heads on top of ResNet features (cached/frozen or fine-tuned).

backbone   : identity for cached features, or an ImageNet ResNet that is fine-tuned end to end
adapter    : shared feature adapter (the only parameters used for utility scoring)
classifier : linear classifier on adapter output
proj       : contrastive projection head (SupCon / TGP)
proxy_proj : maps classifier weights to proxies (PCL only)
"""
import torch.nn as nn
from torchvision import models


class ResNetBackbone(nn.Module):
    """ImageNet ResNet up to global pooling. BatchNorm is kept frozen (DomainBed convention).

    finetune: "all" trains every layer, "layer4" trains only the last block.
    """

    def __init__(self, arch="resnet18", finetune="all"):
        super().__init__()
        weights = {"resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
                   "resnet50": models.ResNet50_Weights.IMAGENET1K_V2}[arch]
        net = getattr(models, arch)(weights=weights)
        self.out_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.net = net
        if finetune == "layer4":
            for name, p in net.named_parameters():
                p.requires_grad = name.startswith("layer4")
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        return self.net(x)


class AdapterNet(nn.Module):
    def __init__(self, in_dim=512, hid_dim=512, out_dim=256, proj_dim=128, num_classes=7, dropout=0.0,
                 backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        if backbone is not None:
            in_dim = backbone.out_dim
        self.adapter = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hid_dim), nn.ReLU(inplace=False),
            nn.Linear(hid_dim, out_dim), nn.ReLU(inplace=False),
        )
        self.classifier = nn.Linear(out_dim, num_classes)
        self.proj = nn.Sequential(nn.Linear(out_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, proj_dim))
        self.proxy_proj = nn.Linear(out_dim, proj_dim)

    def forward(self, x):
        h = self.adapter(self.backbone(x))
        return h, self.classifier(h)

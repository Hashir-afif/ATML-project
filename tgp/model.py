"""Trainable heads on top of frozen ResNet-18 features.

adapter    : shared feature adapter (the only parameters used for utility scoring)
classifier : linear classifier on adapter output
proj       : contrastive projection head (SupCon / TGP)
proxy_proj : maps classifier weights to proxies (PCL only)
"""
import torch.nn as nn


class AdapterNet(nn.Module):
    def __init__(self, in_dim=512, hid_dim=512, out_dim=256, proj_dim=128, num_classes=7, dropout=0.0):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hid_dim), nn.ReLU(inplace=False),
            nn.Linear(hid_dim, out_dim), nn.ReLU(inplace=False),
        )
        self.classifier = nn.Linear(out_dim, num_classes)
        self.proj = nn.Sequential(nn.Linear(out_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, proj_dim))
        self.proxy_proj = nn.Linear(out_dim, proj_dim)

    def forward(self, x):
        h = self.adapter(x)
        return h, self.classifier(h)

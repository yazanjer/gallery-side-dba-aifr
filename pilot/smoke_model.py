"""Tiny IR-style network (conv + BN + PReLU blocks, BN-Linear-BN output) for CPU smoke tests only."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.res = nn.Sequential(nn.BatchNorm2d(i), nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.PReLU(o),
                                 nn.Conv2d(o, o, 3, s, 1, bias=False), nn.BatchNorm2d(o))
        self.sc = nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return self.res(x) + self.sc(x)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.PReLU(16))
        self.body = nn.Sequential(Block(16, 16, 2), Block(16, 32, 2), Block(32, 32, 2), Block(32, 64, 2))
        self.output_layer = nn.Sequential(nn.BatchNorm2d(64), nn.Flatten(), nn.Linear(64 * 7 * 7, 512), nn.BatchNorm1d(512))

    def forward(self, x):
        y = self.output_layer(self.body(self.input_layer(x)))
        return y, y.norm(dim=1, keepdim=True)

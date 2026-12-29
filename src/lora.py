"""Parameter-efficient and partial adaptation of a face-recognition backbone.

Three ways of opening the network, applied to the same CVLface release:
  lora   low-rank adapters on the deepest fraction of Conv2d / Linear layers; the original weights stay frozen
         (W' = W + (alpha / r) B A, B initialised to zero, so training starts at the released model);
  last   the deepest fraction of layers (and their BatchNorm affine parameters) is unfrozen;
  full   every parameter is trainable.
BatchNorm running statistics are never updated (the model stays in eval mode), so the three methods differ
only in which parameters receive gradients.
"""
from __future__ import annotations

import math
import re

import torch
from torch import nn


class LoRAConv(nn.Module):
    def __init__(self, base: nn.Conv2d, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, base.dilation,
                           groups=1, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False); self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))


def _layers(model):
    """(qualified name, module, parent, attribute) of every Conv2d / Linear in forward-definition order."""
    out = []
    for pname, parent in model.named_modules():
        for attr, child in parent.named_children():
            if isinstance(child, (nn.Conv2d, nn.Linear)) and not isinstance(parent, (LoRAConv, LoRALinear)):
                out.append((f"{pname}.{attr}" if pname else attr, child, parent, attr))
    return out


def deepest(model, frac: float):
    L = _layers(model)
    k = max(1, int(round(frac * len(L))))
    return L[len(L) - k:], len(L)


def apply(model, method: str, frac: float = 0.5, r: int = 8, alpha: float = 16.0) -> dict:
    """Configure `model` in place. Returns a description (counts, names of the first adapted layer)."""
    for p in model.parameters():
        p.requires_grad_(False)
    info = {"method": method, "frac": frac}
    if method == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    elif method == "last":
        sel, n = deepest(model, frac); info.update(n_layers=n, n_selected=len(sel), first=sel[0][0])
        names = {s[0] for s in sel}
        for name, m, _, _ in sel:
            for p in m.parameters():
                p.requires_grad_(True)
        # BatchNorm / PReLU parameters that belong to the selected depth range
        mods = list(model.named_modules()); first_idx = next(i for i, (nm, _) in enumerate(mods) if nm in names)
        for nm, m in mods[first_idx:]:
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.PReLU)):
                for p in m.parameters():
                    p.requires_grad_(True)
    elif method == "lora":
        sel, n = deepest(model, frac); info.update(n_layers=n, n_selected=len(sel), first=sel[0][0], r=r, alpha=alpha)
        for _, m, parent, attr in sel:
            w = LoRAConv(m, r, alpha) if isinstance(m, nn.Conv2d) else LoRALinear(m, r, alpha)
            w.to(next(m.parameters()).device)
            setattr(parent, attr, w)
    elif method == "frozen":
        pass
    else:
        raise ValueError(method)
    info["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info["total"] = sum(p.numel() for n_, p in model.named_parameters() if not re.search(r"\.(A|B)\.weight$", n_))
    info["share"] = info["trainable"] / max(1, info["total"])
    return info


def trainable_state(model) -> dict:
    """Only the parameters that training changed (adapters, or the unfrozen layers)."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().half().cpu() for k, v in model.state_dict().items() if k in keep}

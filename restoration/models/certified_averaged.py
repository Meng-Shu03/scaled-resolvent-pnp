import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundedCircularConv2d(nn.Module):
    """Circular convolution with a provable l2 operator-norm upper bound.

    If K_s is the channel matrix at spatial offset s, Young's inequality and
    the triangle inequality give ||Conv_K||_2 <= sum_s ||K_s||_2.  The weight
    used in every forward pass is rescaled so this upper bound is at most the
    requested target.  This bound is conservative, but it does not depend on a
    sampled input or a finite number of power iterations.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 target_norm=0.98, bias=True):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        if not (0.0 < target_norm <= 1.0):
            raise ValueError("target_norm must lie in (0, 1]")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.target_norm = float(target_norm)
        self.weight = nn.Parameter(torch.empty(
            out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def raw_upper_bound(self):
        matrices = self.weight.permute(2, 3, 0, 1).reshape(
            self.kernel_size * self.kernel_size,
            self.out_channels, self.in_channels)
        return torch.linalg.matrix_norm(matrices, ord=2, dim=(-2, -1)).sum()

    def normalized_weight_and_bound(self):
        bound = self.raw_upper_bound()
        scale = torch.clamp(bound / self.target_norm, min=1.0)
        return self.weight / scale, bound / scale

    def forward(self, x):
        weight, _ = self.normalized_weight_and_bound()
        x = F.pad(x, (self.padding,) * 4, mode='circular')
        return F.conv2d(x, weight, self.bias, stride=1, padding=0)


class CertifiedAveragedCNN(nn.Module):
    """D_alpha=(1-alpha)I+alpha R with a certified nonexpansive R."""

    def __init__(self, channels=3, width=16, depth=5, alpha=0.8,
                 layer_norm=0.999, identity_init=True):
        super().__init__()
        if depth < 3:
            raise ValueError("depth must be at least 3")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        self.channels = channels
        self.width = width
        self.depth = depth
        self.alpha = float(alpha)
        self.layer_norm = float(layer_norm)
        self.identity_init = bool(identity_init)
        dims = [channels] + [width] * (depth - 1) + [channels]
        self.layers = nn.ModuleList([
            BoundedCircularConv2d(dims[i], dims[i + 1], 3,
                                  target_norm=layer_norm)
            for i in range(depth)
        ])
        self.activation = nn.ReLU(inplace=False)
        if self.identity_init:
            self._initialize_identity_path()

    @torch.no_grad()
    def _initialize_identity_path(self):
        """Start near an identity map without changing the norm certificate."""
        for index, layer in enumerate(self.layers):
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
            diagonal = min(layer.in_channels, layer.out_channels)
            center = layer.kernel_size // 2
            ids = torch.arange(diagonal)
            layer.weight[ids, ids, center, center] = self.layer_norm
            # A small positive bias activates spare hidden channels so they can
            # leave the zero state during training. Biases do not affect the
            # Lipschitz constant.
            if index < len(self.layers) - 1 and layer.out_channels > diagonal:
                layer.bias[diagonal:] = 1e-3

    def nonexpansive_part(self, x):
        z = x
        for layer in self.layers[:-1]:
            z = self.activation(layer(z))
        return self.layers[-1](z)

    def forward(self, x):
        r = self.nonexpansive_part(x)
        return (1.0 - self.alpha) * x + self.alpha * r

    @torch.no_grad()
    def certificate(self):
        layer_bounds = []
        for layer in self.layers:
            raw = float(layer.raw_upper_bound().detach().cpu())
            used = min(raw, layer.target_norm)
            layer_bounds.append({'raw': raw, 'used_upper_bound': used})
        product = 1.0
        for item in layer_bounds:
            product *= item['used_upper_bound']
        return {
            'method': 'sum of per-offset channel-matrix spectral norms',
            'boundary': 'circular',
            'activation_lipschitz': 1.0,
            'layer_bounds': layer_bounds,
            'R_lipschitz_upper_bound': product,
            'alpha': self.alpha,
            'averaged_by_construction': product <= 1.0 + 1e-7,
        }

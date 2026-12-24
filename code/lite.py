"""LITE (Ismail-Fawaz et al. 2023, 2025) in PyTorch with the layers of the network in the aeon library.

Series with several channels use the multivariate version of the network (LITEMV). The training uses the Adam optimizer
with a learning rate of 0.001, which is halved after 50 epochs without a lower training loss (minimum 0.0001), batches
of 64 series and the network weights with the lowest training loss."""

import numba as nb
import numpy as np
import torch
from torch import nn


@nb.njit(fastmath=True, cache=True)
def _forward(x, w, d, p, y):
    B, C, L = y.shape
    K = w.shape[1]
    z = np.zeros(L + (K - 1) * d, np.float32)
    for b in range(B):
        for c in range(C):
            z[p : p + L] = x[b, c]
            for k in range(K):
                a = w[c, k]
                o = k * d
                for i in range(L):
                    y[b, c, i] += a * z[o + i]


@nb.njit(fastmath=True, cache=True)
def _backward(x, w, d, p, g, gx, gw):
    B, C, L = g.shape
    K = w.shape[1]
    z = np.zeros(L + (K - 1) * d, np.float32)
    q = np.zeros(L + (K - 1) * d, np.float32)
    for b in range(B):
        for c in range(C):
            z[p : p + L] = x[b, c]
            q[:] = 0
            for k in range(K):
                a = w[c, k]
                o = k * d
                t = np.float32(0)
                for i in range(L):
                    v = g[b, c, i]
                    q[o + i] += a * v
                    t += v * z[o + i]
                gw[c, k] += t
            gx[b, c] = q[p : p + L]


class _Depthwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, d, p):
        ctx.save_for_backward(x, w)
        ctx.d, ctx.p = d, p
        y = np.zeros(tuple(x.shape), np.float32)
        _forward(x.detach().contiguous().numpy(), w.detach().numpy(), d, p, y)
        return torch.from_numpy(y)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gx, gw = np.zeros(tuple(x.shape), np.float32), np.zeros(tuple(w.shape), np.float32)
        _backward(x.detach().contiguous().numpy(), w.detach().numpy(), ctx.d, ctx.p, g.contiguous().numpy(), gx, gw)
        return torch.from_numpy(gx), torch.from_numpy(gw), None, None


class Depthwise(nn.Module):
    """One filter for each channel, equal to nn.Conv1d(c, c, k, padding="same", dilation=d, groups=c)"""

    def __init__(self, c, k, d):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c, 1, k))
        self.d, self.p = d, (k - 1) * d // 2
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return _Depthwise.apply(x, self.weight[:, 0], self.d, self.p)


def fixed_filters():
    """Fixed filters for increasing, decreasing and peak shapes"""
    F = [np.where(np.arange(k) % 2 == 0, -1.0, 1.0) for k in (2, 4, 8, 16, 32, 64)]
    F += [np.where(np.arange(k) % 2 == 0, 1.0, -1.0) for k in (2, 4, 8, 16, 32, 64)]
    for k in (4, 8, 16, 32, 64):
        a = np.linspace(0, 1, k // 4 + 1)[1:] ** 2
        b = a[::-1]
        F.append(np.concatenate([-a, -b, 2 * a, 2 * b, -a, -b]))
    return F


def convolution(c, f, k, d=1, separable=False):
    if separable:
        return nn.Sequential(Depthwise(c, k, d), nn.Conv1d(c, f, 1, bias=False))
    return nn.Conv1d(c, f, k, padding="same", dilation=d, bias=False)


class LITE(nn.Module):
    def __init__(self, channels, classes, f=32, k=40):
        super().__init__()
        several = channels > 1
        self.first = nn.ModuleList([convolution(channels, f, k // 2**i, separable=several) for i in range(3)])
        self.fixed_layers = nn.ModuleList()
        out, groups = (channels, channels) if several else (1, 1)
        for w in fixed_filters():
            layer = nn.Conv1d(channels, out, len(w), padding="same", groups=groups, bias=False)
            layer.weight = nn.Parameter(torch.tensor(np.tile(w, (out, 1, 1)), dtype=torch.float32), requires_grad=False)
            self.fixed_layers.append(layer)
        norm = lambda n: nn.BatchNorm1d(n, eps=1e-3, momentum=0.01)
        width = 3 * f + len(self.fixed_layers) * out
        self.norm1 = norm(width)
        self.second, self.norm2 = convolution(width, f, k // 2, 2, True), norm(f)
        self.third, self.norm3 = convolution(f, f, k // 4, 4, True), norm(f)
        self.output = nn.Linear(f, classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)) and m.weight.requires_grad:
                nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def fixed(self, x):
        with torch.no_grad():
            return torch.relu(torch.cat([layer(x) for layer in self.fixed_layers], 1))

    def forward(self, x, z=None):
        x = torch.cat([layer(x) for layer in self.first] + [self.fixed(x) if z is None else z], 1)
        x = torch.relu(self.norm1(x))
        x = torch.relu(self.norm2(self.second(x)))
        x = torch.relu(self.norm3(self.third(x)))
        return self.output(x.mean(2))


class LITEClassifier:
    def __init__(self, seed, epochs, batch=64):
        self.seed, self.epochs, self.batch = seed, epochs, batch

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mean, self.sd = X.mean((0, 2), keepdims=True), X.std((0, 2), keepdims=True) + 1e-8
        self.classes_, t = np.unique(y, return_inverse=True)
        Z, t = torch.tensor((X - self.mean) / self.sd, dtype=torch.float32), torch.tensor(t)
        self.network = LITE(X.shape[1], len(self.classes_))
        optimizer = torch.optim.Adam([p for p in self.network.parameters() if p.requires_grad], 1e-3, eps=1e-7)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=50, min_lr=1e-4)
        loss_function = nn.CrossEntropyLoss()
        fixed = self.network.fixed(Z)
        lowest, best = np.inf, None
        for _ in range(self.epochs):
            self.network.train()
            order = torch.randperm(len(X))
            total = 0.0
            for i in range(0, len(X), self.batch):
                j = order[i : i + self.batch]
                if len(j) < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(self.network(Z[j], fixed[j]), t[j])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(j)
            total /= len(X)
            schedule.step(total)
            if total < lowest:
                lowest, best = total, {k: v.clone() for k, v in self.network.state_dict().items()}
        self.network.load_state_dict(best)
        self.loss_ = lowest
        return self

    def predict_proba(self, X):
        self.network.eval()
        Z = torch.tensor((X - self.mean) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return np.concatenate([torch.softmax(self.network(Z[i : i + 256]), 1).numpy() for i in range(0, len(Z), 256)])

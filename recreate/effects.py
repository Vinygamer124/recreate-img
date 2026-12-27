"""Định nghĩa toán học của từng tùy chọn: đây là thứ model học để bắt chước."""
import math, random
import torch
import torch.nn.functional as F
from .model import COND


def blur(x, sigma):
    if sigma < 0.1:
        return x
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).repeat(3, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k[:, None, None, :], groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[:, None, :, None], groups=3)


def motion(x, length):
    n = int(round(length))
    if n < 2:
        return x
    n |= 1
    k = torch.ones(3, 1, 1, n, device=x.device, dtype=x.dtype) / n
    return F.conv2d(F.pad(x, (n // 2, n // 2, 0, 0), mode="replicate"), k, groups=3)


def style_camera(x):
    """Máy ảnh chuyên nghiệp: nhiều vi chi tiết, tương phản chữ S nhẹ."""
    x = (x + 0.45 * (x - blur(x, 1.0)) + 0.12 * (x - blur(x, 5.0))).clamp(0, 1)
    return x + 0.12 * (x * x * (3 - 2 * x) - x)


def style_phone(x):
    """Điện thoại: nâng vùng tối (HDR), bão hoà hơn, làm sắc viền."""
    x = x.clamp(0, 1)
    x = x + 0.12 * x * (1 - x) ** 2 * 2
    g = (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x = g + (x - g) * 1.12
    return x + 0.6 * (x - blur(x, 0.8))


def apply(clean, depth, noise, cond):
    """clean/depth/noise: (1,C,H,W); cond: list theo thứ tự COND. Trả về ảnh đích."""
    c = dict(zip(COND, cond))
    x = clean
    if c["style_camera"]:
        x = style_camera(x)
    elif c["style_phone"]:
        x = style_phone(x)
    if c["clarity"] > 0:
        x = x + 0.9 * c["clarity"] * (x - blur(x, 1.2))
    elif c["clarity"] < 0:
        x = blur(x, -3.0 * c["clarity"])
    if c["dof"] > 0:  # xoá phông: càng xa chủ thể (ở giữa ảnh) càng mờ
        h, w = depth.shape[-2:]
        focus = depth[..., h // 3:2 * h // 3 + 1, w // 3:2 * w // 3 + 1].median()
        dist = ((depth - focus).abs() * 2.0).clamp(0, 1)
        half, full = blur(x, 2.0 * c["dof"]), blur(x, 5.0 * c["dof"])
        t = dist * 2
        x = torch.where(t < 1, x + (half - x) * t, half + (full - half) * (t - 1))
    if c["motion"] > 0:
        x = motion(x, 15 * c["motion"])
    if c["grain"] > 0:  # hạt ảnh do seed quyết định
        x = x + 0.04 * c["grain"] * noise
    return x.clamp(0, 1)


def random_cond(rng=random):
    if rng.random() < 0.1:  # không tùy chọn gì: học giữ y nguyên
        return [1.0] + [0.0] * (len(COND) - 1)
    style = rng.choice([0, 1, 2])
    cond = [float(style == i) for i in range(3)]
    cond.append(0.0 if rng.random() < 0.4 else round(rng.uniform(-1, 1), 3))
    cond += [0.0 if rng.random() < 0.7 else round(rng.random(), 3) for _ in range(2)]
    cond.append(0.0 if rng.random() < 0.5 else round(rng.random(), 3))
    return cond


def make_noise(seed, h, w):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(1, 1, h, w, generator=g)

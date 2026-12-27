import torch
import torch.nn.functional as F
from .effects import blur


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-10)))


def ssim(a, b):
    mu_a, mu_b = blur(a, 1.5), blur(b, 1.5)
    va, vb = blur(a * a, 1.5) - mu_a ** 2, blur(b * b, 1.5) - mu_b ** 2
    cov = blur(a * b, 1.5) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
                  ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean())


def detail_ratio(out, tgt):
    """<1: mịn nhựa / mất chi tiết; >1: bịa hạt hoặc quá sắc."""
    def energy(x):
        return (x - blur(x, 1.0)).abs().mean()
    return float(energy(out) / energy(tgt).clamp_min(1e-6))


def passed(m, t):
    fails = []
    for k in ("psnr", "ssim", "identity_psnr"):
        if m[k] < t[k]:
            fails.append(f"{k} {m[k]:.3f} < {t[k]}")
    if m.get("lpips") is not None and m["lpips"] > t["lpips"]:
        fails.append(f"lpips {m['lpips']:.3f} > {t['lpips']}")
    lo, hi = t["detail_ratio"]
    if not lo <= m["detail_ratio"] <= hi:
        fails.append(f"detail_ratio {m['detail_ratio']:.3f} ngoài [{lo}, {hi}]")
    return fails

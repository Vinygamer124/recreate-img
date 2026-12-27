"""Loss giữ chi tiết, chống mịn nhựa, chống đổi khung cảnh. Cố ý không dùng GAN (dễ bịa chi tiết)."""
import torch
import torch.nn.functional as F


def grad(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


class Loss:
    def __init__(self, weights, device, use_lpips=True):
        self.w = weights
        self.lpips = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)

    def __call__(self, out, tgt):
        w = self.w
        loss = torch.sqrt((out - tgt) ** 2 + 1e-6).mean() * w["pixel"]
        loss += sum(F.l1_loss(a, b) for a, b in zip(grad(out), grad(tgt))) * w["edge"]
        o, t = torch.fft.rfft2(out.float(), norm="ortho"), torch.fft.rfft2(tgt.float(), norm="ortho")
        loss += (o - t).abs().mean() * w["frequency"]
        loss += F.l1_loss(F.avg_pool2d(out, 16), F.avg_pool2d(tgt, 16)) * w["structure"]
        if self.lpips is not None:
            loss += self.lpips(out * 2 - 1, tgt * 2 - 1).mean() * w["perceptual"]
        return loss

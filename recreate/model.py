"""Model image-to-image nhỏ (NAFNet-lite + điều kiện số). KHÔNG có bộ hiểu văn bản."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Vector điều kiện cố định, thứ tự không được đổi (app/index.html dùng cùng thứ tự)
COND = ["style_original", "style_camera", "style_phone", "clarity", "dof", "motion", "grain"]


class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        return (x - mu) / torch.sqrt(var + 1e-6) * self.w + self.b


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = LayerNorm2d(c), LayerNorm2d(c)
        self.c1 = nn.Conv2d(c, c * 2, 1)
        self.dw = nn.Conv2d(c * 2, c * 2, 3, padding=1, groups=c * 2)
        self.ca = nn.Conv2d(c, c, 1)
        self.c2 = nn.Conv2d(c, c, 1)
        self.f1 = nn.Conv2d(c, c * 2, 1)
        self.f2 = nn.Conv2d(c, c, 1)
        self.film = nn.Linear(len(COND), c * 2)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.beta = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 1e-2))

    def forward(self, x, cond):
        s, t = self.film(cond)[:, :, None, None].chunk(2, 1)
        a, b = self.dw(self.c1(self.n1(x) * (1 + s) + t)).chunk(2, 1)
        y = a * b
        y = y * self.ca(y.mean((2, 3), keepdim=True))
        x = x + self.c2(y) * self.beta
        a, b = self.f1(self.n2(x)).chunk(2, 1)
        return x + self.f2(a * b) * self.gamma


class Stage(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.blocks = nn.ModuleList([Block(c) for _ in range(n)])

    def forward(self, x, cond):
        for b in self.blocks:
            x = b(x, cond)
        return x


class RecreateNet(nn.Module):
    def __init__(self, width=32, enc=(2, 2, 4), mid=8, dec=(2, 2, 2)):
        super().__init__()
        self.stride = 2 ** len(enc)
        self.head = nn.Conv2d(4, width, 3, padding=1)  # RGB + nhiễu từ seed
        self.enc, self.down, self.up, self.dec = (nn.ModuleList() for _ in range(4))
        c = width
        for n in enc:
            self.enc.append(Stage(c, n))
            self.down.append(nn.Conv2d(c, c * 2, 2, 2))
            c *= 2
        self.mid = Stage(c, mid)
        for n in dec:
            self.up.append(nn.Sequential(nn.Conv2d(c, c * 2, 1), nn.PixelShuffle(2)))
            c //= 2
            self.dec.append(Stage(c, n))
        self.tail = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)  # khởi đầu = giữ nguyên ảnh

    def forward(self, image, noise, cond):
        h, w = image.shape[-2:]
        s = self.stride
        ph, pw = (s - h % s) % s, (s - w % s) % s
        x = F.pad(torch.cat([image, noise], 1), (0, pw, 0, ph), mode="replicate")
        x = self.head(x)
        skips = []
        for stage, down in zip(self.enc, self.down):
            x = stage(x, cond)
            skips.append(x)
            x = down(x)
        x = self.mid(x, cond)
        for up, stage, skip in zip(self.up, self.dec, reversed(skips)):
            x = stage(up(x) + skip, cond)
        return image + self.tail(x)[..., :h, :w]


def build(cfg):
    m = cfg["model"]
    return RecreateNet(m["width"], tuple(m["enc"]), m["mid"], tuple(m["dec"]))

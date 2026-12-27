"""Dataset: ảnh gốc chất lượng cao -> (ảnh người dùng bị suy giảm, ảnh đích theo tùy chọn)."""
import io, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from . import effects

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in EXT)


def to_tensor(img):
    return torch.from_numpy(np.array(img, np.float32) / 255).permute(2, 0, 1)[None]


def to_pil(t):
    return Image.fromarray((t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8))


def degrade(x, rng):
    """Mô phỏng ảnh upload thực tế: thu nhỏ, mờ nhẹ, nhiễu, nén JPEG. 35% giữ sạch."""
    if rng.random() < 0.35:
        return x
    h, w = x.shape[-2:]
    if rng.random() < 0.5:
        x = effects.blur(x, rng.uniform(0.2, 1.2))
    if rng.random() < 0.5:
        s = rng.uniform(0.6, 1.0)
        x = F.interpolate(x, scale_factor=s, mode="bicubic", align_corners=False)
        x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False)
    if rng.random() < 0.5:
        g = torch.Generator().manual_seed(rng.getrandbits(31))
        x = x + torch.randn(x.shape, generator=g) * rng.uniform(0.003, 0.025)
    buf = io.BytesIO()
    to_pil(x).save(buf, "JPEG", quality=rng.randint(55, 97))
    return to_tensor(Image.open(buf).convert("RGB"))


def load_depth(path, depth_dir, size):
    if depth_dir:
        d = Path(depth_dir) / (path.stem + ".png")
        if d.exists():
            return Image.open(d).convert("L").resize(size, Image.BILINEAR)
    return None


class Pairs(Dataset):
    def __init__(self, files, patch, depth_dir=None, length=None, fixed=False, require_depth=True):
        if not files:
            raise SystemExit("Không có ảnh nào. Chạy scripts/prepare_data.py trước.")
        self.files, self.patch, self.depth_dir = files, patch, depth_dir
        self.length, self.fixed, self.require_depth = length or len(files), fixed, require_depth

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        # fixed=True: cùng một mẫu test qua mọi vòng để so sánh được
        rng = random.Random(1000 + i) if self.fixed else random.Random(random.getrandbits(64))
        path = self.files[i % len(self.files)] if self.fixed else rng.choice(self.files)
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        depth = load_depth(path, self.depth_dir, img.size)
        has_depth = depth is not None
        if not has_depth:
            if self.require_depth:
                raise SystemExit(f"Thiếu depth map cho {path.name}. Chạy prepare_data.py --depth")
            depth = Image.new("L", img.size, 0)
        p = self.patch
        if min(img.size) < p:
            s = p / min(img.size)
            size = (math.ceil(img.width * s), math.ceil(img.height * s))
            img, depth = img.resize(size, Image.BICUBIC), depth.resize(size)
        x0, y0 = rng.randint(0, img.width - p), rng.randint(0, img.height - p)
        box = (x0, y0, x0 + p, y0 + p)
        img, depth = img.crop(box), depth.crop(box)
        if not self.fixed and rng.random() < 0.5:
            img, depth = ImageOps.mirror(img), ImageOps.mirror(depth)
        clean = to_tensor(img)
        d = torch.from_numpy(np.array(depth, np.float32) / 255)[None, None]
        seed = rng.getrandbits(31)
        noise = effects.make_noise(seed, p, p)
        cond = effects.random_cond(rng)
        if not has_depth:
            cond[4] = 0.0
        target = effects.apply(clean, d, noise, cond)
        return {"image": degrade(clean, rng)[0], "noise": noise[0], "cond": torch.tensor(cond),
                "target": target[0], "seed": seed, "name": path.name}

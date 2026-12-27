#!/usr/bin/env python3
"""Tải/lọc dataset, tách 10+ ảnh test cố định, tạo depth map (cho xoá phông).

DIV2K chỉ được dùng cho nghiên cứu học thuật; Flickr2K không có giấy phép thống nhất.
Muốn dùng thương mại: bỏ --download và chép ảnh bạn có quyền vào data/raw/.
"""
import argparse, hashlib, shutil, subprocess, sys, zipfile
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recreate.data import list_images

URLS = ["https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
        "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--download", action="store_true", help="tải DIV2K (~3.7GB)")
    ap.add_argument("--small", action="store_true", help="chỉ tải tập valid 100 ảnh (demo)")
    ap.add_argument("--depth", action="store_true", help="tạo depth map bằng Depth Anything V2 Small")
    ap.add_argument("--min-side", type=int, default=720)
    ap.add_argument("--test", type=int, default=50)
    a = ap.parse_args()
    root = Path(a.root); raw = root / "raw"; raw.mkdir(parents=True, exist_ok=True)
    if a.download:
        for url in URLS[1:] if a.small else URLS:
            z = root / url.rsplit("/", 1)[1]
            if not z.with_suffix(".done").exists():
                subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(z), url], check=True)
                zipfile.ZipFile(z).extractall(raw)
                z.with_suffix(".done").touch()
    train, test = root / "train", root / "test"
    train.mkdir(exist_ok=True); test.mkdir(exist_ok=True)
    seen, good = set(), []
    for p in list_images(raw):
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                if min(im.size) < a.min_side:
                    continue
        except Exception:
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:20]
        if h not in seen:  # bỏ ảnh trùng để test không lọt vào train
            seen.add(h); good.append((h, p))
    good.sort()  # chia theo hash: ổn định khi thêm ảnh mới
    n_test = min(a.test, max(10, len(good) // 10))
    have = {p.stem for p in list_images(test)} | {p.stem for p in list_images(train)}
    missing = max(0, n_test - len(list_images(test)))
    for h, p in good:
        if h in have:
            continue
        dst = test if missing > 0 else train
        missing -= dst == test
        shutil.copy2(p, dst / (h + p.suffix.lower()))
    print(f"train={len(list_images(train))} test={len(list_images(test))}")
    if len(list_images(test)) < 10 or not list_images(train):
        raise SystemExit("Chưa đủ ảnh: cần >10 ảnh đủ lớn trong data/raw/ (hoặc dùng --download)")
    if a.depth:
        from transformers import pipeline
        import torch
        pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                        device=0 if torch.cuda.is_available() else -1)
        out = root / "depth"; out.mkdir(exist_ok=True)
        for p in list_images(train) + list_images(test):
            dst = out / (p.stem + ".png")
            if not dst.exists():
                d = pipe(Image.open(p).convert("RGB"))["depth"]
                d.save(dst)


if __name__ == "__main__":
    main()

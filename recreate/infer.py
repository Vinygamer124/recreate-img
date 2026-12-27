"""Tạo lại ảnh trên máy tính: python -m recreate.infer anh.jpg --ratio 4:5 --res 1080 --style camera --seed 7"""
import argparse
import numpy as np
from PIL import Image, ImageOps
from .data import to_tensor, to_pil
from .effects import make_noise


def frame(img, ratio, res):
    """Cắt giữa theo tỉ lệ (không vẽ thêm khung cảnh) rồi đưa cạnh ngắn về res."""
    if ratio != "original":
        a, b = map(float, ratio.split(":"))
        r = a / b
        w, h = img.size
        cw, ch = (round(h * r), h) if w / h > r else (w, round(w / r))
        img = img.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
    s = res / min(img.size)
    return img.resize((round(img.width * s / 2) * 2, round(img.height * s / 2) * 2), Image.LANCZOS)


def tiled(sess, image, noise, cond, tile=384, overlap=32):
    _, _, h, w = image.shape
    out, weight = np.zeros_like(image), np.zeros((1, 1, h, w), np.float32)
    step = tile - overlap
    for y in range(0, max(1, h - overlap), step):
        for x in range(0, max(1, w - overlap), step):
            y0, x0 = max(0, min(y, h - tile)), max(0, min(x, w - tile))
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            o = sess.run(None, {"image": image[..., y0:y1, x0:x1], "noise": noise[..., y0:y1, x0:x1], "cond": cond})[0]
            ramp = lambda n: np.minimum(1, (np.minimum(np.arange(n), n - 1 - np.arange(n)) + 1) / overlap).astype(np.float32)
            m = np.outer(ramp(y1 - y0), ramp(x1 - x0))[None, None]
            out[..., y0:y1, x0:x1] += o * m
            weight[..., y0:y1, x0:x1] += m
    return np.clip(out / weight, 0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--model", default="runs/main/export/recreate.onnx")
    ap.add_argument("--out", default="output.png")
    ap.add_argument("--ratio", default="original")
    ap.add_argument("--res", type=int, default=720)
    ap.add_argument("--style", choices=["original", "camera", "phone"], default="original")
    for k in ("clarity", "dof", "motion", "grain"):
        ap.add_argument("--" + k, type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not 540 <= a.res <= 1080:
        ap.error("--res phải từ 540 đến 1080")
    import onnxruntime as ort, torch
    img = frame(ImageOps.exif_transpose(Image.open(a.input)).convert("RGB"), a.ratio, a.res)
    cond = [float(a.style == s) for s in ("original", "camera", "phone")] + [a.clarity, a.dof, a.motion, a.grain]
    image = to_tensor(img).numpy()
    noise = make_noise(a.seed, img.height, img.width).numpy()
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    to_pil(torch.from_numpy(tiled(sess, image, noise, np.array([cond], np.float32)))).save(a.out)
    print("Đã lưu", a.out, img.size)


if __name__ == "__main__":
    main()

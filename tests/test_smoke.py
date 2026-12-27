"""Chạy toàn bộ đường ống trên ảnh giả, CPU, ~1-2 phút: python tests/test_smoke.py"""
import os, shutil, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from recreate import train, export, bench, infer, effects
from recreate.model import build

shutil.rmtree("data_smoke", ignore_errors=True); shutil.rmtree("runs/smoke", ignore_errors=True)
rng = np.random.default_rng(0)
for split, n in (("train", 12), ("test", 10)):
    Path(f"data_smoke/{split}").mkdir(parents=True)
    for i in range(n):
        im = Image.new("RGB", (192, 160), tuple(int(v) for v in rng.integers(0, 255, 3)))
        d = ImageDraw.Draw(im)
        for _ in range(20):
            x, y = rng.integers(0, 160, 2)
            d.rectangle([x, y, x + 25, y + 18], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
        im.save(f"data_smoke/{split}/{i}.png")

# model mới phải trả đúng ảnh gốc; seed cố định phải ra cùng nhiễu
net = build({"model": {"width": 8, "enc": [1, 1], "mid": 1, "dec": [1, 1]}})
x = torch.rand(1, 3, 37, 51)
assert torch.equal(net(x, effects.make_noise(1, 37, 51), torch.zeros(1, 7)), x)
assert torch.equal(effects.make_noise(5, 8, 8), effects.make_noise(5, 8, 8))

cfg = "configs/smoke.yaml"
for cycle in (1, 2):  # vòng 2 phải nối tiếp checkpoint
    code = train.main(["--config", cfg, "--minutes", "0.2"])
    assert code in (0, 10, 20)
    assert Path(f"runs/smoke/reports/cycle_{cycle:03d}.html").read_text(encoding="utf-8").count("<h3>") == 10
export.main(["--config", cfg])
infer.main(["data_smoke/test/0.png", "--model", "runs/smoke/export/recreate.onnx", "--ratio", "1:1",
            "--res", "540", "--style", "phone", "--seed", "3", "--out", "runs/smoke/out.png"])
assert Image.open("runs/smoke/out.png").size == (540, 540)
bench.main(["--config", cfg, "--res", "540"])
print("SMOKE OK")

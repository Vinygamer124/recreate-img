"""Xuất ONNX (fp32 + fp16), đối chiếu với PyTorch, kiểm tra giới hạn 500MB."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import yaml
from .model import build, COND


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run = Path(cfg["run_dir"])
    c = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    net = build(cfg)
    net.load_state_dict(c["ema"]); net.eval()
    out = run / "export"; out.mkdir(exist_ok=True)
    path = out / "recreate.onnx"
    ex = (torch.rand(1, 3, 128, 128), torch.randn(1, 1, 128, 128), torch.zeros(1, len(COND)))
    torch.onnx.export(net, ex, str(path), input_names=["image", "noise", "cond"], output_names=["output"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "noise": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)

    import onnx, onnxruntime as ort
    onnx.checker.check_model(str(path))
    # đối chiếu ở kích thước KHÁC lúc export để chắc chắn shape động hoạt động
    test = (torch.rand(1, 3, 200, 136), torch.randn(1, 1, 200, 136), torch.tensor([[0., 1, 0, .5, .3, 0, .2]]))
    with torch.no_grad():
        ref = net(*test).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": test[0].numpy(), "noise": test[1].numpy(), "cond": test[2].numpy()})[0]
    diff = float(np.abs(ref - got).max())
    assert diff < 1e-3, f"ONNX lệch PyTorch: {diff}"

    from onnxconverter_common import float16
    fp16 = out / "recreate_fp16.onnx"
    onnx.save(float16.convert_float_to_float16(onnx.load(str(path)), keep_io_types=True), str(fp16))
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in (path, fp16)}
    assert max(sizes.values()) < 500, f"Vượt 500MB: {sizes}"
    fp16_diff = None
    try:
        s16 = ort.InferenceSession(str(fp16), providers=["CPUExecutionProvider"])
        g16 = s16.run(None, {"image": test[0].numpy(), "noise": test[1].numpy(), "cond": test[2].numpy()})[0]
        fp16_diff = float(np.abs(ref - g16).max())
    except Exception as e:
        print("Cảnh báo: fp16 không chạy được, hãy dùng bản fp32:", e)
    info = {"size_mb": sizes, "fp32_max_diff": diff, "fp16_max_diff": fp16_diff}
    (out / "export.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()

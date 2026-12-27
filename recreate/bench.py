"""Giả lập điện thoại: CPU giới hạn luồng + hệ số chậm. CHỈ LÀ ƯỚC LƯỢNG, không thay máy thật."""
import argparse, json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import psutil
import yaml
from .infer import tiled

PROFILES = {"cao_cap": (4, 1.5), "tam_trung": (4, 3.0), "gia_re": (2, 6.0)}  # (luồng, hệ số chậm giả định)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--res", type=int, nargs="+", default=[540, 720, 1080])
    a = ap.parse_args(argv)
    run = Path(yaml.safe_load(open(a.config, encoding="utf-8"))["run_dir"])
    model = run / "export" / "recreate.onnx"
    proc, results = psutil.Process(), []
    for name, (threads, slow) in PROFILES.items():
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.enable_cpu_mem_arena = False
        sess = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])
        for res in a.res:
            h, w = res, res * 4 // 3
            x = np.random.rand(1, 3, h, w).astype(np.float32)
            n = np.random.randn(1, 1, h, w).astype(np.float32)
            c = np.array([[0, 1, 0, 0, 0, 0, 0]], np.float32)
            peak = [proc.memory_info().rss]

            class Probe:
                def run(self, *args):
                    r = sess.run(*args); peak[0] = max(peak[0], proc.memory_info().rss); return r
            t = time.time()
            tiled(Probe(), x, n, c)
            sec = time.time() - t
            results.append({"máy": name, "độ_phân_giải": f"{w}x{h}", "giây_trên_host": round(sec, 2),
                            "giây_ước_tính": round(sec * slow, 2), "ram_đỉnh_MB": round(peak[0] / 1e6)})
            print(results[-1], flush=True)
    (run / "export" / "benchmark.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

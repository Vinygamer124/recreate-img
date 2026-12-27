"""Báo cáo HTML tự chứa (mở được trên điện thoại): input, tùy chọn, ảnh tạo ra, ảnh đích."""
import base64, html, io, json
from pathlib import Path
from .data import to_pil
from .model import COND


def img(t):
    buf = io.BytesIO()
    to_pil(t).save(buf, "JPEG", quality=95, subsampling=0)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def options(cond, seed):
    c = dict(zip(COND, cond))
    style = "máy ảnh chuyên nghiệp" if c["style_camera"] else "điện thoại" if c["style_phone"] else "giữ nguyên"
    return (f"phong cách: {style} · rõ(+)/mờ(-): {c['clarity']:+.2f} · xoá phông: {c['dof']:.2f} · "
            f"nhoè chuyển động: {c['motion']:.2f} · hạt: {c['grain']:.2f} · seed: {seed}")


def write(out_dir, cycle, summary, rows):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    body = [f"<h1>Vòng {cycle}</h1><pre>{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}</pre>"]
    for i, r in enumerate(rows, 1):
        body.append(f"<h3>Test {i}: {html.escape(r['name'])}</h3><p>{options(r['cond'], r['seed'])}<br>"
                    f"PSNR {r['psnr']:.2f} · SSIM {r['ssim']:.4f} · chi tiết {r['detail']:.2f}</p><div class=g>"
                    + "".join(f"<figure>{img(r[k])}<figcaption>{label}</figcaption></figure>"
                              for k, label in [("image", "Input"), ("output", "Model tạo"), ("target", "Đích")])
                    + "</div>")
    page = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            "<style>body{font:15px sans-serif;margin:12px}.g{display:flex;flex-wrap:wrap;gap:8px}"
            "figure{margin:0;flex:1 1 260px}img{width:100%}pre{white-space:pre-wrap}</style>" + "".join(body))
    path = out / f"cycle_{cycle:03d}.html"
    path.write_text(page, encoding="utf-8")
    (out / f"cycle_{cycle:03d}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

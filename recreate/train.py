"""Huấn luyện theo vòng cố định (mặc định 320 phút), tự nối tiếp, dừng khi đạt chuẩn."""
import argparse, copy, json, math, os, random, time
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from . import effects, metrics, report
from .data import Pairs, list_images
from .losses import Loss
from .model import build

EXIT_DONE, EXIT_CONTINUE, EXIT_STUCK = 0, 10, 20


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # ghi nguyên tử: mất điện không hỏng checkpoint


@torch.no_grad()
def evaluate(net, test_set, loss_fn, device, n_report=10):
    net.eval()
    rows, scores = [], []
    for i in range(len(test_set)):
        s = test_set[i]
        image, noise, cond, target = (s[k][None].to(device) for k in ("image", "noise", "cond", "target"))
        output = net(image, noise, cond).clamp(0, 1)
        lp = float(loss_fn.lpips(output * 2 - 1, target * 2 - 1).mean()) if loss_fn.lpips else None
        o, t = output.cpu(), target.cpu()
        m = {"psnr": metrics.psnr(o, t), "ssim": metrics.ssim(o, t), "detail_ratio": metrics.detail_ratio(o, t), "lpips": lp}
        # kiểm tra "không đổi thay": ảnh sạch + không tùy chọn gì => phải ra y chang
        clean = target
        neutral = torch.tensor([[1., 0, 0, 0, 0, 0, 0]], device=device)
        m["identity_psnr"] = metrics.psnr(net(clean, noise, neutral).clamp(0, 1).cpu(), clean.cpu())
        scores.append(m)
        if len(rows) < n_report:
            rows.append({"name": s["name"], "cond": s["cond"].tolist(), "seed": s["seed"], "psnr": m["psnr"],
                         "ssim": m["ssim"], "detail": m["detail_ratio"], "image": s["image"][None],
                         "output": o, "target": t})
    mean = {k: (None if scores[0][k] is None else sum(x[k] for x in scores) / len(scores)) for k in scores[0]}
    return mean, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--minutes", type=float, help="ghi đè thời lượng 1 vòng")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    minutes = args.minutes if args.minutes is not None else cfg["train"]["cycle_minutes"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(cfg["run_dir"]); run.mkdir(parents=True, exist_ok=True)
    ckpt = run / "last.pt"

    d, t = cfg["data"], cfg["train"]
    files = list_images(d["train_dir"])
    test_files = list_images(d["test_dir"])
    if len(test_files) < 10:
        raise SystemExit("Cần ít nhất 10 ảnh test trong " + d["test_dir"])
    common = dict(depth_dir=d.get("depth_dir"), require_depth=d["require_depth"])
    train_set = Pairs(files, t["patch"], length=10 ** 7, **common)
    test_set = Pairs(test_files, t["test_size"], fixed=True, length=max(10, min(len(test_files), 100)), **common)
    loader = DataLoader(train_set, t["batch"], num_workers=t["workers"], drop_last=True,
                        pin_memory=device == "cuda", persistent_workers=t["workers"] > 0)

    net = build(cfg).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=1e-4, betas=(0.9, 0.99))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = Loss(cfg["loss"], device, cfg["use_lpips"])
    state = {"step": 0, "cycle": 0, "elapsed": 0.0, "history": []}
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=True)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        state = c["state"]
        print(f"Nối tiếp từ vòng {state['cycle']}, step {state['step']}")

    def checkpoint():
        save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
              "scaler": scaler.state_dict(), "state": state, "model_cfg": cfg["model"]}, ckpt)

    # elapsed được lưu lại: nếu bị ngắt giữa chừng, vòng chạy nốt phần còn thiếu
    budget, start, last_save, losses = minutes * 60, time.time(), time.time(), []
    base = state["elapsed"]
    net.train()
    for batch in loader:
        warm = min(1.0, (state["step"] + 1) / t["warmup_steps"])
        phase = min(base + time.time() - start, budget) / max(budget, 1)
        for g in opt.param_groups:  # cosine trong mỗi vòng
            g["lr"] = t["lr"] * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * phase)))
        image, noise, cond, target = (batch[k].to(device, non_blocking=True) for k in ("image", "noise", "cond", "target"))
        with torch.autocast(device, enabled=amp):
            out = net(image, noise, cond)
        loss = loss_fn(out.float(), target)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        state["step"] += 1
        decay = min(t["ema"], state["step"] / (state["step"] + 10))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, 1 - decay)
        losses.append(loss.item())
        now = time.time()
        if now - last_save > t["save_minutes"] * 60:
            state["elapsed"] = base + now - start
            checkpoint(); last_save = now
            print(f"step {state['step']} loss {sum(losses[-100:]) / len(losses[-100:]):.4f}")
        if base + now - start >= budget:
            break

    state["cycle"] += 1
    state["elapsed"] = 0.0
    mean, rows = evaluate(ema, test_set, loss_fn, device)
    fails = metrics.passed(mean, cfg["targets"])
    state["history"].append(mean["psnr"])
    h, pat = state["history"], t["patience_cycles"]
    stuck = len(h) > pat and max(h[-pat:]) < max(h[:-pat]) + 0.05
    status = "ĐẠT CHUẨN" if not fails else "DỪNG: không tiến bộ, cần xem lại dữ liệu/cấu hình" if stuck or state["cycle"] >= t["max_cycles"] else "TIẾP TỤC"
    summary = {"trạng_thái": status, "vòng": state["cycle"], "step": state["step"],
               "loss": sum(losses[-500:]) / max(1, len(losses[-500:])),
               "trung_bình_test": mean, "chưa_đạt": fails, "số_ảnh_test": len(test_set)}
    checkpoint()
    path = report.write(run / "reports", state["cycle"], summary, rows)
    (run / "status.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(status, "| báo cáo:", path)
    return EXIT_DONE if not fails else EXIT_STUCK if status.startswith("DỪNG") else EXIT_CONTINUE


if __name__ == "__main__":
    raise SystemExit(main())

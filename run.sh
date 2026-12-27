#!/usr/bin/env bash
# Tự động toàn bộ: dữ liệu -> train từng vòng -> báo cáo -> (đạt chuẩn) -> ONNX -> benchmark
# Dùng: ./run.sh            (tải DIV2K cho mục đích nghiên cứu)
#       OWN_DATA=1 ./run.sh (chỉ dùng ảnh trong data/raw)
set -euo pipefail
cd "$(dirname "$0")"
CFG=${CFG:-configs/default.yaml}
if [ "${OWN_DATA:-0}" = 1 ]; then python scripts/prepare_data.py --depth; else python scripts/prepare_data.py --download --depth; fi
while true; do
  code=0; python -m recreate.train --config "$CFG" || code=$?
  case $code in
    0) break ;;                       # đạt chuẩn
    10) echo "Chưa đạt, sang vòng tiếp theo" ;;
    20) echo "Dừng vì không tiến bộ. Xem báo cáo trong runs/*/reports"; exit 20 ;;
    *) exit $code ;;
  esac
done
python -m recreate.export --config "$CFG"
python -m recreate.bench --config "$CFG"

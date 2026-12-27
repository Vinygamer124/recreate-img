# recreate-mobile: tạo lại ảnh (Image-to-Image) chạy trên điện thoại

Model CNN nhỏ, không hiểu văn bản. Chỉ nhận ảnh, vài con số tùy chọn và seed.

> Repo này **chưa có trọng số đã huấn luyện**. Bạn cần train trên máy có GPU trước.

## Chạy tự động

```bash
pip install -r requirements.txt
./run.sh              # tải DIV2K (chỉ dùng nghiên cứu) -> train -> báo cáo -> ONNX -> benchmark
OWN_DATA=1 ./run.sh   # chỉ dùng ảnh của bạn trong data/raw/
```

- Mỗi vòng 320 phút, xong ghi `runs/main/reports/cycle_XXX.html` (10 ảnh test: input, tùy chọn, ảnh tạo, ảnh đích).
- Tự nối tiếp từ `runs/main/last.pt`; bị ngắt thì chạy lại lệnh, vòng chạy nốt phần còn thiếu.
- Dừng khi đạt mọi ngưỡng trong `configs/default.yaml`, hoặc khi 4 vòng không tiến bộ / đủ 30 vòng.
- GitHub Actions: `.github/workflows/train.yml` (cần self-hosted runner có GPU).

## Demo trên GitHub (CPU)

Actions → `demo-cpu` → Run workflow. Train 30 phút trên 90 ảnh DIV2K, tải artifact `demo-report-onnx`. Chỉ để xem quy trình: chất lượng chưa dùng được và không học xoá phông.

## Tùy chọn

| Tùy chọn | Giá trị |
|---|---|
| Tỉ lệ | gốc, 1:1, 4:5, 3:4, 4:3, 9:16, 16:9 (cắt giữa, không vẽ thêm) |
| Chất lượng (cạnh ngắn) | 540–1080 |
| Phong cách | giữ nguyên, máy ảnh chuyên nghiệp, điện thoại |
| Mờ / rõ | -1 … +1 |
| Xoá phông, nhoè chuyển động, hạt | 0 … 1 |
| Seed | quyết định mẫu hạt ảnh |

## Dùng trên điện thoại

Đặt `runs/main/export/recreate.onnx` cạnh `app/index.html`, đưa lên một host HTTPS (ví dụ GitHub Pages) và mở bằng trình duyệt điện thoại. Ảnh được xử lý ngay trên máy. Lần đầu cần mạng để tải onnxruntime-web.

Trên máy tính: `python -m recreate.infer anh.jpg --ratio 4:5 --res 1080 --style camera --seed 7`

## Giới hạn cần biết

- **Giữ khung cảnh**: kiến trúc cộng phần sửa vào ảnh gốc, có metric `identity_psnr`; không dùng GAN/diffusion. Đây là giảm rủi ro, không phải bảo đảm tuyệt đối.
- **Phong cách** là công thức xử lý ảnh trong `recreate/effects.py`, model học bắt chước. Muốn giống máy ảnh thật cần cặp ảnh chụp cùng cảnh (điện thoại và DSLR).
- **Seed** chỉ có tác dụng khi "hạt" > 0. Seed trên web và trên Python cho mẫu hạt khác nhau.
- **Độ phân giải** lớn hơn ảnh gốc là phóng to rồi làm nét, không khôi phục được chi tiết đã mất.
- **Benchmark** là ước lượng từ CPU máy chủ nhân hệ số giả định; hãy đo trên máy thật.
- **Dữ liệu**: DIV2K chỉ cho nghiên cứu học thuật. Dùng thương mại thì thay bằng ảnh bạn có quyền.

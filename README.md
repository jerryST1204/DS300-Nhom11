# DS300 · Khuyến nghị nhạc Việt · V6

Đọc [bàn giao TV1](HANDOFF.md), [thống kê và giới hạn](reports/EDA.md), [nguồn](source/README.md) và [kế hoạch nhóm](projectplan.md).

Dùng Python 3.11 trở lên tại thư mục gốc.

```sh
python -m pip install -r requirements.txt
python -B scripts/validate.py
python -B load_data.py
```

Dữ liệu đã sẵn sàng trong `data/`. Full là holdout nội bộ. Chạy `python -B scripts/build.py` khi cần dựng lại các tập chia từ bản chụp đã làm sạch. Sau đó chạy lại kiểm tra. Không cần tải nhạc hoặc chạy Ollama để sử dụng dữ liệu.

CSV dùng UTF-8. Có thể chạy `python -B scripts/export_excel_csv.py` để tạo bản có BOM cho Excel trong thư mục tạm bị Git bỏ qua.

## Thư mục làm việc

Nhánh bàn giao là `tv1-data`. TV2 bắt đầu với [HANDOFF.md](HANDOFF.md) và `load_data.py`.

| Đường dẫn | Nội dung |
|---|---|
| `data/processed/` | Danh mục, ánh xạ ID và playlist |
| `data/embeddings/` | Vector và mặt nạ dữ liệu có sẵn |
| `data/splits/` | Full, Warm và K-core |
| `scripts/` | Dựng dữ liệu, kiểm tra, phân tích và xuất CSV |
| `scripts/collection/` | Công cụ thu thập và nhập dữ liệu nguồn |
| `source/` | Bản chụp nguồn và kế hoạch lấy mẫu |
| `reports/` | Báo cáo EDA, thống kê và các bảng trong `review/` |

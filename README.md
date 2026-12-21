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


---

# DS300 · Hệ khuyến nghị âm nhạc

Dự án sử dụng dữ liệu ZingMP3 V6. Các thành phần dữ liệu và mô hình được tách theo nhóm thực hiện.

- `data/` và `load_data.py` chứa dữ liệu V6 và giao diện đọc.
- `tv2/` chứa mô hình truy xuất và xếp hạng M0–M6.
- `tv3/` chứa hội thoại, bộ nhớ phiên, lọc điều kiện, tìm kiếm, playlist và thử nghiệm LLM.

## Chạy thử TV3

Dùng môi trường Python có các thư viện của `tv2/requirements-tested.txt`. Tại thư mục gốc, chạy `run_test_web.bat` trên Windows hoặc

```powershell
python -X utf8 -B -m tv3.lab
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765). Xem [hướng dẫn kiểm thử](LOCAL_TEST_GUIDE.md) và [bàn giao TV3](tv3/README.md).

## Kiểm thử

```powershell
python -X utf8 -B -m unittest discover -s tv3/tests
python -X utf8 -B -m tv3.benchmark holdout
```

Kết quả TV3 được lưu trong [tv3/results](tv3/results/FINAL_AUDIT.md). Playlist Zing phản ánh sự đồng xuất hiện bài hát, chưa thể hiện lịch sử nghe cá nhân.

## TV3 Music Recommendation Lab

Chạy `run_test_web.bat` để mở Web Local. Xem [hướng dẫn](LOCAL_TEST_GUIDE.md), [kiểm toán TV3](tv3/results/FINAL_AUDIT.md) và [bàn giao](HANDOFF.md). Mặc định dùng M7. Hybrid và LLM là các cấu hình thử nghiệm.

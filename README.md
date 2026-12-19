# DS300 · Bàn giao dữ liệu V5

V5 bổ sung train, rà ngôn ngữ và vector lời trên nền V4. Xem [kết quả và giới hạn](reports/V5.md) và [hướng dẫn bàn giao](HANDOFF.md). Chạy `python -B scripts/validate_v5.py`. Đọc dữ liệu bằng `load_v5.py`.

## Dữ liệu nền V4

Đọc reports/EDA.md để xem mục tiêu, mẫu số và giới hạn. Bản V4 giữ danh mục, vector và test V2, bổ sung playlist thật và chia tập bằng mã playlist.

Cài numpy và scipy. Chạy python -B scripts/validate.py, python -B scripts/validate_warm.py và python -B load_v2.py. TV2 dùng load_catalog(), load_split() cho Full, load_split('selected') cho K-core, load_split('warm') cho Warm. Hàng vector và cột ma trận theo song_id. Chỉ huấn luyện trên train. TV3 dùng page_url và masks của vector. Kết quả test là chẩn đoán do cách chọn nguồn có sử dụng thống kê tổng hợp V2.

## Vector trên Git

Vector được chia thành các tệp `*.000.npy` đến `*.002.npy` để dùng Git thông thường. `load_v2.py` đọc các phần theo đúng thứ tự và hỗ trợ truy cập theo hàng. Dùng `vectors["emotion"][song_id]` hoặc lát cắt. Chạy `python -B scripts/validate.py` và `python -B scripts/validate_warm.py` sau khi clone.

Thư mục source lưu bản chụp nguồn và mã xử lý. Việc dựng lại cần dữ liệu V2 trong workspace theo cấu trúc của mã nguồn.

## Tài liệu nhóm

Xem [bàn giao](HANDOFF.md), [kế hoạch](projectplan.md) và [báo cáo dữ liệu](reports/EDA.md).

## CSV trong Excel

Các CSV chính dùng UTF-8. Để Excel nhận đúng dấu tiếng Việt khi mở trực tiếp, chạy `python -B scripts/export_excel_csv.py`. Bản sao có UTF-8 BOM được tạo trong `exports/excel_csv/`, giữ nguyên nội dung ô. Các bản sao này được bỏ qua khi commit. Trong VS Code, mở CSV gốc với mã hóa UTF-8.

## Cấu trúc thư mục

- `data/` chứa danh mục, vector và các tập chia.
- `reports/` chứa báo cáo và kết quả rà soát.
- `source/` chứa bản chụp nguồn và mã xử lý V4.
- `scripts/` chứa công cụ kiểm tra và xuất CSV cho Excel.
- `exports/excel_csv/` chứa các bản sao CSV tạo trên máy.

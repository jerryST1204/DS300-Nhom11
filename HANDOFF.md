# Bàn giao TV1

## Dữ liệu hiện hành

Danh mục 30.633 bài, 3.799 playlist và 90.071 cặp. Singleton 47,92% trên 28.665 bài có tương tác. Cold-start 28,27% trên cùng 5.054 lượt đích test V2. Phạm vi và giới hạn chọn nguồn được ghi trong [báo cáo](reports/EDA.md).

## TV2

Cài `python -m pip install -r requirements.txt`. Chạy `python -B scripts/validate.py` và `python -B scripts/validate_warm.py`. Dùng `load_catalog()` và `load_split()` trong `load_v2.py`. Full là tập đánh giá chính. `load_split('warm')` dành cho lọc cộng tác trên bài có ít nhất hai playlist train. Báo cáo độ phủ khi dùng Warm. Chỉ huấn luyện trên train.

## TV3

Dùng `data/processed/tracks.csv` để tra thông tin và `page_url` khi có. Vector và cột ma trận theo `song_id`. Kiểm tra masks trước khi dùng vector summary. Dùng kết quả TV2 cho demo.

## Giới hạn

Playlist là ngữ cảnh biên tập. Nhãn ngôn ngữ có phần suy đoán. Cách chọn nguồn ban đầu dùng thống kê tổng hợp V2, nên kết quả test mang tính chẩn đoán.

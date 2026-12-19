# Bàn giao TV1

## Bổ sung V5

Đọc [kết quả V5](reports/V5.md). Train Full V5 có thêm 290 playlist. Test mới chỉ có một truy vấn một bài đầu vào, chưa đủ để đánh giá mô hình. Giữ giới hạn này khi báo cáo.

TV2 dùng `load_v5()` trong `load_v5.py` để đọc train và test bổ sung. Validation vẫn lấy từ V4. `load_lyrics()` trả mã bài và vector lời BGE-M3 1.024 chiều cho 341 bài. Chạy `python -B scripts/validate_v5.py` để kiểm tra.

## Dữ liệu hiện hành

Danh mục 30.633 bài, 3.799 playlist và 90.071 cặp. Singleton 47,92% trên 28.665 bài có tương tác. Cold-start 28,27% trên cùng 5.054 lượt đích test V2. Phạm vi và giới hạn chọn nguồn được ghi trong [báo cáo](reports/EDA.md).

## TV2

Cài `python -m pip install -r requirements.txt`. Chạy `python -B scripts/validate.py` và `python -B scripts/validate_warm.py`. Dùng `load_catalog()` và `load_split()` trong `load_v2.py`. Full là tập đánh giá chính. `load_split('warm')` dành cho lọc cộng tác trên bài có ít nhất hai playlist train. Báo cáo độ phủ khi dùng Warm. Chỉ huấn luyện trên train.

## TV3

Dùng `data/processed/tracks.csv` để tra thông tin và `page_url` khi có. Vector và cột ma trận theo `song_id`. Kiểm tra masks trước khi dùng vector summary. Dùng kết quả TV2 cho demo.

## Giới hạn

Playlist là ngữ cảnh biên tập. Nhãn ngôn ngữ có phần suy đoán. Cách chọn nguồn ban đầu dùng thống kê tổng hợp V2, nên kết quả test mang tính chẩn đoán.

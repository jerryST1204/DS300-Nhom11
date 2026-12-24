# Kiểm tra trước khi chốt đồ án

## Đã kiểm tra trên danh mục hiện tại

- `python -X utf8 -B -m scripts.validate_zing_only` kiểm tra hash, ID, vector, tập chia và checkpoint. Kết quả đạt với 28.665 bài.
- `python -X utf8 -B -m unittest discover -s recommendation -p "test_*.py"` đạt 45 kiểm thử sau khi chuyển hai kiểm thử lỗi sang dữ liệu V7. Các phép kiểm chứng hồ sơ V6 vẫn được lưu riêng trong `recommendation/verify.py`.
- `python -X utf8 -B -m unittest discover -s assistant/tests -p "test_*.py"` đạt 117 kiểm thử.
- Sửa nhãn phiên bản trên giao diện và kiểm tra nguồn cấu hình khi dùng chế độ so sánh.

## Phạm vi bằng chứng

Chia tập theo playlist. Bài mẫu và bài đích không giao nhau trong từng truy vấn. Các mô hình cộng tác được học từ tập train. Bài hát có thể xuất hiện ở nhiều tập theo các playlist khác nhau, phù hợp bài toán bổ sung playlist trên danh mục đã biết. Tập test đã được xem trước đây nên chỉ dùng như holdout nội bộ. Các nguồn bên ngoài chỉ đánh giá các bài ghép được với danh mục ZingMP3. Chưa có điểm chấm người nghe thật.

Two-Tower học từ đặc trưng nội dung và các cặp đồng xuất hiện trong train. Khi trình bày, mô tả rõ nguồn giám sát của mô hình và phân biệt với Content Cosine.

## Trước khi nộp

1. Chốt một bản Lyrics, kiểm tra ID và vector rồi cập nhật manifest cùng checkpoint liên quan.
2. Chọn trọng số trên validation, khóa cấu hình, ghi rõ giới hạn nếu chạy lại test đã xem.
3. Sinh lại bảng và hình từ cùng kết quả. Cập nhật báo cáo và slide.
4. Điền tên, MSSV và giảng viên. Kiểm tra điều kiện bài seminar trên 8 trang với giảng viên vì bản Garg và cộng sự trên arXiv dài 6 trang.
5. Chạy demo, kiểm tra hội thoại nhiều lượt và lưu bản dự phòng.

# Tích hợp mô hình

Khởi tạo `MusicRecommender()` một lần. Dùng `recommend(seed_ids)` để lấy tối đa 100 ứng viên hoặc `suggest(seed_ids, top_k=10)` để hiển thị kết quả. Mã bài phải tồn tại trong danh mục.

`rank` và `score` mô tả thứ tự và điểm xếp hạng. Với `explain=True`, dùng `reason` và `evidence` để đối chiếu các tín hiệu đã sử dụng. Điểm không phải xác suất người nghe thích bài.

Biến thể metadata là thử nghiệm trên Validation. Kết quả Test đã khóa thuộc cấu hình được ghi trong hồ sơ thực nghiệm tương ứng.

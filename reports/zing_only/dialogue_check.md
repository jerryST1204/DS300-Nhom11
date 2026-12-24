# Hiểu yêu cầu và hội thoại

Chạy python -X utf8 -m scripts.check_dialogue từ thư mục gốc. Kết quả ở dialogue_check.json. Chạy offline với bốn lỗi LLM mô phỏng. Không dùng tập Test xếp hạng.

## Kiểm tra lại 30 tình huống, 44 lượt

Bản lưu cũ đạt 22/30. Tại đầu và cuối lần thực nghiệm, tiêu chí gốc cho 23/30. Ca 28 đã đạt từ trước khi sửa. Bộ tiêu chí hiện hành cho 30/30. Đây là hai cách chấm cùng đầu vào, không phải mức tăng chất lượng mô hình.

- Ca 11–14 kiểm tra trực tiếp mười bài khác nhau khớp ngôn ngữ, thể loại hoặc nghệ sĩ khi không có bài mẫu. Ca 15 kiểm tra nhãn buồn suy đoán. Trước đây bộ chấm bắt buộc hỏi lại.
- Ca 27–30 kiểm tra mã lỗi, chế độ và thứ tự trùng với lần chạy mặc định không gọi LLM. Ca 27 và 29 khác thứ tự trước khi đa dạng hóa nghệ sĩ.
- Bộ thống kê gốc gọi 60 lượt bài ngoài danh sách truy xuất ban đầu là invalid. Chỉ số này bao gồm gợi ý trực tiếp và bài bổ sung từ danh mục. Không dùng nó để suy ra số ID giả.

## Kiểm tra bổ sung

14 lượt bao gồm đổi ngôn ngữ, giữ khoảng năm và phủ định, không lặp, nhận diện Vũ. và Đen Vâu, ánh xạ nhẹ nhàng sang nhãn thư giãn yếu, phân biệt không lời với truy vấn lời. Thiếu nhãn Indie hoặc bản thu đúng nghệ sĩ phải báo rõ. Nhận diện chủ đề và đoạn lời chỉ để định tuyến hoặc hỏi lại. Chưa đánh giá tìm kiếm lời thực tế.

100 unit test hội thoại đạt khi chạy theo nhóm sau khi lần chạy gộp thiếu bộ nhớ. Kiểm thử tiền tố tên nghệ sĩ dùng dữ liệu giả lập riêng vì danh mục hiện không có bản gốc yêu cầu. Có ca độc lập kiểm tra thiếu bản gốc. Chưa có chấm điểm của người nghe.

# Lyrics Semantic Search

Ứng dụng chat local gọi MusicEngine.reply. Khởi động lại tiến trình web nếu đang chạy phiên bản cũ. Ollama cục bộ cần bge-m3:latest. Chạy python -X utf8 -m unittest assistant.tests.test_lyrics để kiểm tra chức năng.

- Thử “Nhạc Việt nói về chia tay từ 2020 đến 2024, tránh rap”, sau đó “Cho thêm 5 bài giống vậy”. Dùng “Đặt lại” để xóa phiên.
- Câu hỏi được giữ dấu và mã hóa bằng BGE-M3. So sánh cosine với 3.186 vector 1.024 chiều. Lọc điều kiện cứng, bài mẫu, bài bị chặn và đã hiển thị. Giữ tối đa 100 bài có cosine dương trong 10% gần nhất toàn chỉ mục. Ngưỡng tương đối thử nghiệm có thể bỏ sót bài của nghệ sĩ ít dữ liệu và không chứng minh độ phù hợp.
- Khi có bài mẫu, RRF k=60 nhận thêm bốn bảng xếp hạng, chỉ cộng điểm cho bài trong danh sách lời. MMR λ=0,9 trên Song Text Embedding rồi hạn chế lặp nghệ sĩ. Khi không có bài mẫu, chỉ dùng thứ hạng lời trước MMR. Luồng gợi ý thông thường giữ cấu hình cũ.
- Đoạn lời được tra riêng bằng chuỗi từ liên tiếp sau chuẩn hóa dấu, hoa thường và dấu câu. Tệp tùy chọn .work/lyrics_text.jsonl gồm mỗi dòng một đối tượng có track_id và lyrics. Chỉ xét ID trong chỉ mục Lyrics. Hiện chưa có kho văn bản nên ứng dụng báo thiếu dữ liệu. Không dùng cosine làm bằng chứng khớp câu.
- Đã thử trực tiếp Ollama với câu hỏi về tình yêu đơn phương, chia tay, tuổi trẻ, điều kiện nghệ sĩ, năm, nhạc Việt và loại Rap. Chưa có đánh giá relevance. Bộ 50 câu và so sánh các phương pháp thuộc lần thực nghiệm.

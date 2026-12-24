# Tìm kiếm theo nội dung lời bài hát

## Thiết kế

Cố định 50 câu trong assistant/tests/lyrics50.json trước khi chạy. Có 10 câu tình yêu, 10 chia tay, mỗi nhóm còn lại 5 câu gồm gia đình, quê hương, tuổi trẻ, động lực, tình bạn và điều kiện kết hợp. Mỗi câu bắt đầu phiên mới, không dùng bài mẫu. Đây là bộ kiểm tra phát triển. Lần đầu NLU nhận đúng 49/50 chủ đề và bộ lọc. Đã sửa lỗi tách “của cha” thành nghệ sĩ và đo lại trên cùng bộ câu, đạt 50/50. Xem before_nlu.json và results.json.

Ba phương pháp chỉ xét cùng 3.186 ID có Lyrics. Truy vấn do BGE-M3 mã hóa. Metadata dùng vector Summary, Lyrics dùng vector lời, Combined lấy trung bình hai cosine 50/50. Giữ cùng ngưỡng 10% gần nhất của mỗi phương pháp, điều kiện bắt buộc, RRF một danh sách, MMR và giới hạn lặp nghệ sĩ. Không thay đổi cấu hình ứng dụng. Thời gian đo trong engine gồm NLU, gọi Ollama local và xếp hạng sau khởi động, xóa cache vector câu hỏi trước mỗi lượt. Thứ tự xen kẽ ngẫu nhiên seed 42. Mỗi cặp câu và phương pháp đo một lần, không tính giao diện. Chạy lại bằng python -m scripts.lyrics_lyrics_pilot trước khi thay dữ liệu. Sao lưu kết quả trước khi chạy lại.

| Phương pháp | Đủ 10 bài | P50 ms | P95 ms | Vi phạm trên lượt bài có điều kiện |
|---|---:|---:|---:|---:|
| Metadata | 48/50 | 118,82 | 149,44 | 0/30 |
| Lyrics | 48/50 | 113,94 | 164,73 | 0/30 |
| Metadata + Lyrics | 48/50 | 116,95 | 138,63 | 0/30 |

45/45 câu chủ đề có kết quả. Chỉ 3/5 câu có ràng buộc trả kết quả. Câu 48 về tình yêu của Vũ. và 49 về tình bạn bằng tiếng Anh không có bài thỏa điều kiện trong nhóm gần nhất. Không suy rộng ra cả danh mục. Metadata và Lyrics trùng 57/480 vị trí tính theo giao tập Top 10 mỗi câu, không yêu cầu cùng hạng. Sự khác nhau không chứng minh chất lượng. Không chọn cấu hình từ độ trễ một lượt.

## Chấm thủ công

Sao chép blind_template.csv cho mỗi người chấm. Có 1.008 cặp câu và bài khác nhau, đã trộn thứ tự trong từng câu, không hiển thị phương pháp. Mở URL, nghe và đánh giá dựa vào nội dung lời. Không dựa riêng vào tiêu đề hoặc sở thích âm nhạc. Điền score bằng 2 nếu chủ đề chính khớp rõ, 1 nếu liên quan một phần, 0 nếu không liên quan hoặc vi phạm điều kiện. Nếu không nghe được, để trống và ghi note để kiểm tra lại. Không tự gán 0.

Chạy python -m scripts.score_lyrics_lyrics_pilot duong_dan.csv khi đủ điểm. Precision@10 tính trên 50 câu, vị trí thiếu tính 0. NDCG@10 dùng danh sách lý tưởng từ hợp Top 10 của ba phương pháp và bỏ các câu có IDCG bằng 0, báo riêng số câu đủ điều kiện. Chưa có điểm người nghe thật.

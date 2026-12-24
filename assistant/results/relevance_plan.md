# Kiểm tra relevance trước khi xem kết quả

Mã nền 03e072e. Lấy 30 playlist không hoàn lại từ Full Validation đã sắp theo playlist_id, random.Random(3008). Không lọc theo kết quả. Mẫu thăm dò độc lập với 30 ca hội thoại, dùng validation đã từng dùng chọn tham số TV2. Giữ nguyên Test.

Giả lập yêu cầu ưu tiên nghệ sĩ chính của seed đầu tiên theo artist_normalized. Không đọc target khi xếp hạng. M7 giữ nguyên Top 20 sau lọc. M8 dùng nguyên rerank, giữ cả lượt dự phòng. Baseline bổ sung đưa bài có nghệ sĩ đó lên đầu, ổn định theo hạng M7. Cả ba xếp cùng danh sách.

Chỉ số chính là NDCG@10 trên toàn bộ đáp án bị ẩn, trung bình đều theo playlist. Chênh lệch M8 trừ M7, bootstrap ghép cặp 10.000 lần, seed 3008. Chỉ coi là có bằng chứng cải thiện trên mẫu nếu cận dưới khoảng percentile 95% lớn hơn 0. Báo cả Recall@10, HR@10, số bài cùng nghệ sĩ trong Top 10, thắng/hòa/thua, lỗi và độ trễ. Các chỉ số phụ dùng mô tả. Sự đồng xuất hiện trong playlist là đại diện gián tiếp cho mức liên quan. Không suy rộng thành sở thích thật.

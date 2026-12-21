# Cơ sở nghiên cứu và cách đọc kết quả

Bài của Garg, Jain và Fazekas, [Multi-Modal Semantic Expansion with Constrained LLM Reranking for Conversational Music Recommendation](https://arxiv.org/abs/2608.23484), được nộp lên arXiv ngày 24/08/2026. Nguồn này là bản tiền công bố, chưa xác minh phản biện hay xếp hạng hội nghị. Tác giả mô tả hệ dự thi TalkPlayData Challenge dùng nhiều không gian embedding, BM25 và tín hiệu nghệ sĩ, kết hợp bằng RRF. Họ báo cáo việc chèn bài bằng LLM thiếu kiểm soát làm giảm nDCG trên Blind A. Kết quả đó thuộc dữ liệu và hệ thống của tác giả.

TV3 học ý tưởng kết hợp thứ hạng và giới hạn đầu ra LLM. TV3 sử dụng M6 của TV2, metadata V6 và BGE-M3 trên tối đa 128 ứng viên khi bật. BGE so sánh văn bản trong cùng không gian. Các tín hiệu âm thanh, lời và cảm xúc mà TV2 có được đi qua kênh nội dung TV2. Không so cosine giữa những không gian khác nhau. Mood từ mẫu nhỏ chỉ là tín hiệu mềm. Chưa có lời bài hát đầy đủ trong luồng BGE, cũng chưa lập chỉ mục BGE toàn danh mục.

Playlist Zing là đồng xuất hiện. Các sở thích mô phỏng dùng nghệ sĩ của bài mẫu đầu tiên. Target được đọc sau khi xếp hạng. Các tập TV3 lấy từ Full Validation và loại những playlist đã dùng trước đó cho TV3. TV2 từng sử dụng Validation, vì vậy đây là tập giữ riêng cho thí nghiệm TV3, không phải Test nguyên thủy của TV2. Không chỉnh tham số theo holdout. Thiết kế và số seed nằm trong hybrid_study_plan.md, llm_hybrid_plan.md và context_study_plan.md.

NDCG, Recall và HR dùng toàn bộ target bị ẩn, kể cả bài ngoài nhóm ứng viên. Mọi phương pháp trong một phép so sánh dùng cùng truy vấn. Khoảng tin cậy bootstrap ghép cặp thể hiện độ bất định theo playlist. Các bản summary hybrid/LLM đầu tiên dùng seed bootstrap 3008 do hàm dùng chung. Bản bootstrap_registered_v1.json tính lại theo seed đăng ký 3010 và 3011. Không thay đổi thứ hạng hoặc nhãn. Kết quả semantic chỉ gồm 10 ca đã định trước và có thể rất nhiễu.

Benchmark NLU kiểm tra nhãn trường và xung đột, chưa phải phép đo mức hài lòng. holdout_post_v2 là kết quả trước sửa lỗi tiền tố nghệ sĩ. holdout_diagnostic_v3 là lần chạy lại sau khi đã xem lỗi, chỉ dùng chẩn đoán. Nhãn không đổi. Ca tiếng lóng còn chưa khớp nhãn. Không dùng kết quả chẩn đoán làm điểm holdout chưa từng xem.

memory_v3 kiểm tra 20 hội thoại do nhóm tự viết, nhãn độc lập với parser. Đối chứng xóa trạng thái sau mỗi lượt. Các trường hợp không có bài nào thỏa trong V6 được tính đúng nếu trả shortfall. Chưa có đánh giá người nghe thực, dữ liệu tương tác cá nhân dài hạn hay nhãn cảm xúc đầy đủ.

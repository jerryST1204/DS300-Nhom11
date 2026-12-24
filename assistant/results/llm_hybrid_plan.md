# Thử nghiệm LLM trên tập giữ riêng

Khóa trước khi chạy. Chọn 10 playlist dev, 10 validation và 20 holdout từ Full Validation sau khi loại các playlist đã dùng ở relevance_v1, Phase 9 và hybrid_study. Sắp theo ID rồi xáo trộn seed 3011. Dùng ba seed của playlist và yêu cầu mô phỏng ưu tiên nghệ sĩ đầu của seed đầu tiên.

So sánh M7, M8, M9 Qwen 3B alpha 0,75 và quy tắc ưu tiên nghệ sĩ trên cùng 20 ứng viên. Chạy Ollama tại localhost, nhiệt độ 0, seed 42, timeout 45 giây. Cấu hình lấy từ Phase 9, không chọn lại trên holdout. Tính NDCG@10, Recall@10, HR@10, Precision@10 và bootstrap ghép cặp 10.000 lần seed 3011. Giữ cả lượt dự phòng. Playlist phản ánh đồng xuất hiện, sở thích mô phỏng chưa được xác nhận bởi người nghe.

# Thử nghiệm M10 đã khóa

Chọn 6 dev, 6 validation, 12 holdout từ Full Validation, loại mọi playlist trong các thử nghiệm TV3 trước, sắp theo ID rồi xáo trộn seed 3012. Mỗi truy vấn có ba seed và sở thích mô phỏng theo nghệ sĩ đầu của seed đầu. Không đọc target trước khi xếp hạng.

So sánh M7, M8, M10 và quy tắc ưu tiên nghệ sĩ trên cùng 20 ứng viên. M10 cung cấp seed, thứ hạng và bằng chứng nguồn cho Qwen 3B, trộn thứ hạng với alpha 0,75 cố định. JSON lỗi hoặc timeout quay về thứ hạng gốc. Báo NDCG@10, Recall@10, HR@10, Precision@10, fallback và bootstrap ghép cặp 10.000 lần seed 3012. Playlist là tín hiệu đồng xuất hiện, chưa phải đánh giá người nghe. Không chọn lại tham số trên holdout.


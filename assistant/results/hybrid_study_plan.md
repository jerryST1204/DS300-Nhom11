# Thiết kế đánh giá hybrid TV3

Khóa trước khi chạy. Từ Full Validation, loại 30 playlist của relevance_v1 và 30 của Phase 9, sắp theo ID, xáo trộn bằng random.Random(3010). Lấy 20 dev, 20 validation, 30 holdout. TV2 đã dùng Validation nên đây là tập giữ riêng cho TV3. Không đọc target khi sinh thứ hạng.

Mỗi truy vấn dùng seed thật trong split. Sở thích mô phỏng là nghệ sĩ đầu của seed đầu tiên. So sánh M7, fusion không metadata, fusion không chấm sở thích và hybrid đầy đủ. Dùng RRF k=60, điểm chuẩn hóa 0,7 RRF + 0,3 sở thích khi có bằng chứng. Không điều chỉnh theo holdout. Semantic BGE-M3 được kiểm tra riêng trên 5 dev và 10 holdout đầu theo thứ tự đã khóa, chỉ trên tập ứng viên truy xuất. Đánh giá thêm hybrid có semantic trên cùng 10 ca.

Chỉ số chính NDCG@10 trên toàn bộ target, kèm Recall@10, HR@10, Precision@10, coverage, độ đa dạng nhãn thể loại, độ trễ, ID trùng và ngoài danh mục. Bootstrap ghép cặp 10.000 lần seed 3010. Báo cả kết quả dự phòng và mẫu chạy thành công. Playlist là đồng xuất hiện, sở thích là mô phỏng, chưa có nhãn người nghe.

# VieMuse — Audio và Lyrics trong Content Cosine

Danh mục ZingMP3 V7 gồm 28.665 bài. Audio tăng từ 4.880 lên 22.267 bài qua bảng bổ sung audio.npz ghép theo ID. Lyrics có ở 14.594 bài. Tập giao 12.728 bài giữ nguyên Mood. Tập giao có 2.702 playlist huấn luyện với 42.050 tương tác, được dựng lại Item-KNN, Implicit ALS và Two-Tower (5 epoch). Two-Tower vẫn dùng Song Text Embedding.

## Thiết lập

Trên 341 truy vấn Validation, mỗi danh mục thử 36 cặp trọng số rồi 16 cấu hình RRF và MMR với cặp tốt nhất có cả hai trọng số dương. Điểm chọn do nhóm quy ước bằng 50% NDCG@10 + 30% Recall@100 + 20% Coverage@100. Xem locked.json. Coverage tính số bài khác nhau từng xuất hiện trong Top 100 chia cho 28.665. Giữ nguyên seed và đáp án gốc, kể cả đáp án ngoài tập giao. 104/158 truy vấn Test có seed ngoài tập giao nên nhánh hẹp dùng nguồn cộng tác và Two-Tower V7 cho các truy vấn này rồi giới hạn ứng viên.

## Test trên 158 playlist đã từng được khảo sát

| Cấu hình | NDCG@10 | Recall@100 | Hit@10 | Coverage@100 |
|---|---:|---:|---:|---:|
| V7 gốc | 0,3571 | 59,36% | 74,05% | 31,53% |
| V7 + Audio và Lyrics | 0,3979 | 57,43% | 75,95% | 31,13% |
| Tập giao, tham số cũ | 0,2657 | 38,83% | 65,19% | 24,25% |
| Tập giao + Audio và Lyrics | 0,2981 | 38,53% | 65,19% | 24,53% |

V7 gốc được đo trực tiếp qua legacy=True. Bản chính giữ 45% Song Text, 45% Summary, 5% Lyrics và 5% Audio trong Content Cosine, chuẩn hóa lại theo nguồn khả dụng. RRF k=10, MMR lambda=1 giữ nguyên thứ tự RRF. Hai nguồn mới chỉ tham gia khi có bài mẫu và đặc trưng tương ứng. Bản chính tìm trúng 34/65 lượt đáp án cold-start, bằng V7.

Đối chứng giữ k=10 và lambda=1 (control_test.json) đạt NDCG@10 0,4060 khi bỏ cả Audio và Lyrics, 0,4035 khi chỉ thêm Lyrics 5%. Chưa có bằng chứng Audio cải thiện xếp hạng. Kết quả đo khả năng khôi phục playlist, chưa đo mức hài lòng của người nghe hoặc chất lượng hội thoại.

## Vận hành

Chạy python -B -m assistant.lab từ thư mục dự án. Để quay lại V7, đổi tên serving.json thành serving.disabled.json rồi khởi động lại. Giữ nguyên data và reports/zing_only. Script scripts.prepare_multimodal chỉ chạy khi chưa có thư mục đầu ra và bản sao lưu, cần dữ liệu SQLite cục bộ. scripts.tune_multimodal chấm lại các mô hình đã lưu, không tự thay serving.json.

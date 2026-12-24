# Thử nghiệm bổ sung Lyrics

Giữ cố định Summary metadata mới, Emotion, các mô hình và tham số hợp nhất. So sánh ba cấu hình không dùng Lyrics, dùng 2.186 vector cũ, và dùng 3.186 vector sau mở rộng. Tập xác thực gồm 341 truy vấn, tập kiểm tra gồm 158 truy vấn đã được xem trước. Mỗi truy vấn dùng ba bài mẫu. Lyrics chỉ đóng góp khi có vector ở cả phía bài mẫu và ứng viên.

| Cấu hình | NDCG@10 RRF + MMR validation | NDCG@10 RRF + MMR test | Recall@100 test |
|---|---:|---:|---:|
| Không Lyrics | 0,39130 | 0,35790 | 59,40% |
| 2.186 bài | 0,39264 | 0,35650 | 59,31% |
| 3.186 bài | 0,38927 | 0,36159 | 59,28% |

Theo tiêu chí NDCG@10 trên validation, chọn 2.186 vector cũ cho luồng xếp hạng. Giữ 1.000 vector mới trong dữ liệu để nghiên cứu. Trên test, chênh lệch NDCG giữa bản mở rộng và bản cũ là +0,00509, khoảng bootstrap ghép cặp 95% từ -0,00158 đến +0,01213. Tập test đã được xem trước và kết quả mang tính thăm dò.

Số truy vấn có ít nhất một bài mẫu có Lyrics trên test là 93/158 khi mở rộng. Các chỉ số, thời gian và khoảng bootstrap đầy đủ nằm trong `validation.json` và `test.json`. Mã chạy nằm tại `scripts/compare_lyrics.py`.

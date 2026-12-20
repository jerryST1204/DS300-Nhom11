# TV2 — Kết quả Full Validation V6

Ngày 20/12/2026, dữ liệu tại `419148d98d52a4f03ba10994c139d4a820778664`.
Các số liệu lấy từ bảy tệp `m0_validation.json` đến `m6_validation.json` tại thời điểm tổng hợp.
Các cấu hình được chọn trên Validation trước khi khóa. Xem [kết quả Test chính thức](../test/TEST.md).

## Kết quả trên 341 truy vấn

Mỗi truy vấn có 3 bài đầu vào. Loại các bài đầu vào và mã trùng, giữ tối đa 100 bài.
Tính trung bình chỉ số xếp hạng theo truy vấn, kể cả khi danh sách rỗng.
Độ phủ là số bài khác nhau trong các danh sách Top 100 chia cho 30.633 bài.
Thời gian trung bình tính từ lúc gợi ý đến khi hoàn thành Top 100, không gồm bước học và chấm điểm.
Các lần đo riêng có thể dao động theo tải máy.

| Phương pháp | Recall@100 | Recall@10 | NDCG@10 | HR@10 | Độ phủ | ms/truy vấn |
|---|---:|---:|---:|---:|---:|---:|
| M0 Most Popular | 2,79% | 0,33% | 0,0117 | 7,04% | 0,33% | 0,023 |
| M1 Item-KNN, 200 láng giềng | 21,22% | 7,25% | 0,1402 | 39,59% | 29,28% | 0,174 |
| M2 Implicit ALS, 64 chiều | 23,19% | 6,27% | 0,1391 | 42,23% | 25,58% | 1,913 |
| M3 Content Cosine, bỏ Audio | 45,57% | 24,34% | 0,3310 | 56,89% | 45,67% | 12,444 |
| M4 Two-Tower, vòng 5 | 45,11% | 23,01% | 0,3289 | 60,41% | 60,30% | 2,339 |
| M5 RRF, k = 60 | 58,79% | 26,16% | 0,3871 | 79,47% | 53,70% | 15,733 |
| M6 MMR, λ = 0,90 | 58,79% | 26,09% | 0,3867 | 80,06% | 53,70% | 21,047 |

M1 và M2 học trên Warm Train. Warm Validation giữ 250/341 truy vấn và 4.436/7.349 lượt đích.
Trên Full Validation, 76 truy vấn không có seed khả dụng cho M2 và 76 truy vấn không có láng giềng cho M1.
M5 gộp Top 100 của M1–M4 với trọng số bằng nhau. Recall@100 cao hơn M3 khoảng 13,22 điểm phần trăm.

## M6 và sự đa dạng của 10 bài đầu

M6 xếp lại 100 bài của M5. Chuẩn hóa điểm RRF về [0, 1] theo từng truy vấn,
giữ bài đầu tiên, sau đó cân bằng điểm phù hợp với độ giống cao nhất so với các bài đã chọn.
ILD@10 là trung bình của 1 trừ cosine giữa các cặp vector Emotion trong 10 bài đầu,
rồi lấy trung bình trên 341 truy vấn. Mỗi danh sách đủ 10 bài có 45 cặp.

| λ | Recall@10 | NDCG@10 | HR@10 | ILD@10 |
|---|---:|---:|---:|---:|
| 1,00 (M5) | 26,16% | 0,3871 | 79,47% | 0,3386 |
| 0,90 | 26,09% | 0,3867 | 80,06% | 0,3421 |
| 0,75 | 25,30% | 0,3810 | 79,77% | 0,3481 |
| 0,50 | 24,62% | 0,3700 | 80,65% | 0,3639 |
| 0,25 | 20,53% | 0,3331 | 79,47% | 0,3956 |

Recall@100 và độ phủ Top 100 giữ nguyên ở cả năm cấu hình. Trong các cấu hình tăng ILD@10,
λ = 0,90 giữ được NDCG@10 cao nhất. TV2 đã khóa giá trị này trước khi chấm Test.
ILD dùng cùng vector với bước xếp hạng lại, nên chỉ phản ánh độ khác biệt trong không gian Emotion.
Quy trình tạo Emotion V6 chưa được xác minh đầy đủ. Xem [EDA của TV1](../../../reports/EDA.md).
Full là holdout nội bộ trên danh mục cố định. Cần tránh suy rộng sang người nghe thực tế.

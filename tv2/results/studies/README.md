# Bốn nâng cấp TV2 · V6

Các phép so sánh dưới đây dùng 341 truy vấn Full Validation sau khi nhóm đã xem điểm Test. Mỗi truy vấn có ba bài đầu vào. Không thay đổi các mô hình đang phục vụ demo hay gán kết quả Test cũ cho biến thể mới.

## 1. Lý do gợi ý

Dùng `model.suggest(seed_ids, top_k=10, explain=True)`. Từng bài có lý do bằng tiếng Việt và bằng chứng thứ hạng từ các nguồn đã đề xuất bài đó. Với ba mã demo và bản M4 thêm hai trường, bài “ưng quá chừng” đứng thứ 3 ở M1, thứ 2 ở M2 và thứ 23 ở M4. M3 không đưa bài này vào Top 100. Bài đứng đầu sau khi gộp và vẫn đứng đầu sau MMR. [Cách đọc từng trường](../../docs/handoff_tv3.md).

## 2. Bỏ từng nguồn khỏi M5

Giữ RRF k=60, Top 100 từng nguồn sau khi lọc, cùng quy tắc xử lý điểm bằng nhau. Chỉ thay đổi nguồn bị bỏ. Cột cuối đo NDCG@10 của bản dùng M4 có cả Genre và năm. Chênh lệch Recall tính từ số chưa làm tròn so với bản đầy đủ cùng cột.

| Nguồn giữ lại | Recall@100 gốc | Recall@100 với M4 mới | Thay đổi với M4 mới (điểm %) | NDCG@10 với M4 mới |
|---|---:|---:|---:|---:|
| Đủ bốn nguồn | 58,79% | 59,68% | 0,00 | 0,3959 |
| Bỏ M1 | 57,02% | 58,47% | −1,21 | 0,4257 |
| Bỏ M2 | 55,47% | 57,01% | −2,68 | 0,4195 |
| Bỏ M3 | 54,57% | 54,33% | −5,35 | 0,3229 |
| Bỏ M4 | 56,01% | 56,01% | −3,67 | 0,3243 |

M3 gây mức giảm Recall@100 lớn nhất khi bị bỏ dù điểm riêng thấp hơn M4 mới. Bỏ M1 hoặc M2 giúp tăng NDCG@10 ở bản M4 mới nhưng làm giảm Recall@100. Nhóm ưu tiên tìm ứng viên nên vẫn giữ bốn nguồn. Các chênh lệch phụ thuộc vào những nguồn còn lại và không cộng lại thành tổng đóng góp.

## 3. Tách hai đặc trưng trong M4

Dùng cùng Full Train, seed 42, 64 chiều đầu ra, tối đa 15 vòng, dừng khi ba vòng liên tiếp không cải thiện và chọn vòng có Recall@100 cao nhất. Hai bản chỉ thêm một trường được huấn luyện mới. Hai mốc còn lại lấy từ báo cáo đã lưu với cùng thiết lập. Độ trễ là trung bình từ từng lần chạy riêng, phụ thuộc tải máy.

| Đầu vào M4 | Vòng chọn | Recall@100 | Recall@10 | NDCG@10 | HR@10 | Độ phủ@100 | ms/truy vấn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Emotion | 5 | 45,11% | 23,01% | 0,3289 | 60,41% | 60,30% | 2,339 |
| Emotion + Genre | 10 | 46,99% | 24,27% | 0,3514 | 64,22% | 59,61% | 2,555 |
| Emotion + năm | 14 | 47,79% | 25,11% | 0,3718 | 69,50% | 60,06% | 3,176 |
| Emotion + cả hai | 15 | 47,75% | 24,41% | 0,3702 | 68,62% | 58,53% | 2,203 |

Năm là năm công bố trên Zing. Thêm riêng năm cho Recall@100 cao nhất trong lần chạy này, chỉ hơn cấu hình thêm cả hai khoảng 0,04 điểm phần trăm. Chưa kiểm định ý nghĩa thống kê, chưa đánh giá M5 hoặc M6 với bản chỉ thêm năm. Không suy ra rằng bỏ Genre sẽ giúp hệ thống cuối tốt hơn.

## 4. Cold-start theo bài đầu vào

Một bài được xem là chưa gặp khi không có tương tác trong Full Train. Phân nhóm bằng đầu vào, giữ nguyên toàn bộ đáp án. Bảng ghi Recall@100 trung bình theo playlist. M4 mới dùng cả Genre và năm. M5 và M6 có cùng Recall@100 vì MMR chỉ đổi thứ tự.

| Bài chưa gặp | Truy vấn | M1 | M2 | M3 | M4 gốc | M4 mới | M5/M6 gốc | M5/M6 mới |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 210 | 30,29% | 32,92% | 33,44% | 34,62% | 40,29% | 52,66% | 53,97% |
| 1 | 74 | 10,16% | 11,32% | 59,13% | 56,04% | 54,85% | 62,71% | 63,72% |
| 2 | 33 | 3,70% | 4,73% | 66,17% | 66,21% | 60,95% | 71,66% | 70,03% |
| 3 | 24 | 0,00% | 0,00% | 81,60% | 74,22% | 73,02% | 82,70% | 83,00% |

M1 và M2 học trên Warm Train nên vẫn có 11 truy vấn rỗng ngay ở nhóm 0. Mỗi phương pháp trả rỗng lần lượt ở 11, 22, 19 và 24 truy vấn, đều được tính điểm 0. Nhóm 3 có 24 truy vấn. Các nhóm gồm playlist khác nhau nên không thể kết luận rằng càng nhiều bài chưa gặp thì gợi ý càng dễ. Bản mới giảm ở nhóm 2. Phân tích này khác với việc đếm đáp án chưa gặp.

## Mức tăng Recall@100 của M6 có ổn định không?

Ghép cặp theo mã playlist. Trên 341 cặp, lấy Recall@100 của bản M4 thêm cả hai trường trừ bản gốc rồi tính trung bình. Mức tăng là **0,891 điểm phần trăm**. Có 83 cặp tăng, 223 bằng nhau và 35 giảm.

- Bootstrap theo cặp, lấy lại 341 playlist có hoàn lại mỗi lượt, 20.000 lượt. Khoảng tin cậy percentile 95% từ **−0,008 đến +1,676 điểm phần trăm** chứa 0.
- Kiểm định hai phía đổi dấu ngẫu nhiên từng chênh lệch, 100.000 lượt, hiệu chỉnh cộng 1, p = **0,03076**. Giả thuyết gốc yêu cầu hai nhãn mô hình có thể hoán đổi trong từng cặp. Hai phép tính dùng bộ sinh số ngẫu nhiên khởi tạo bằng 42.

Khoảng percentile và kiểm định đổi dấu dùng các giả định khác nhau nên có thể cho kết luận khác nhau ở mốc 5%. Việc lựa chọn cấu hình trên chính Validation và khả năng các playlist liên quan nhau hạn chế suy luận. Đây là bằng chứng thăm dò, chưa xác nhận cải thiện trên nguồn độc lập. Phép kiểm định chỉ áp dụng cho hai bản M6 trên Validation.

[Số liệu và phiên bản kiểm chứng](recheck.json) · [Mã nguồn tại lần kiểm chứng](source.zip) · [Trọng số Genre](m4_genre.npz) · [Trọng số năm](m4_release_year.npz) · [Mã kiểm tra và vòng học](weights.json)

[Biểu đồ M4](../../docs/figures/m4_ablation.svg) · [Biểu đồ Hybrid](../../docs/figures/hybrid_ablation.svg) · [Biểu đồ cold-start](../../docs/figures/cold_start.svg)

## Chạy lại

```powershell
python -X utf8 -B -m tv2.feature_ablation
python -X utf8 -B -m tv2.validation_study
python -X utf8 -B -m tv2.recheck
python -X utf8 -B -m unittest tv2.tests.integration -v
```

[features.json](features.json) lưu kết quả M4 và Recall từng vòng. [validation.json](validation.json) lưu kết quả Hybrid và từng nhóm cho cả hai phiên bản. Khi chạy lại, kết quả mới nằm trong `exports/feature_ablation/` và `exports/studies/`. Đánh giá các nhóm dùng lại bảng xếp hạng đã tính trong bộ nhớ, nên bỏ thời gian tra bảng khỏi báo cáo. Các lần chạy không ghi đè kết quả đóng gói.

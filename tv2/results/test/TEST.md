# TV2 — Kết quả Full Test V6

Ngày 20/12/2026, nhóm đánh giá 7 phương pháp trên cùng 158 playlist Full Test, gồm 2.876 lượt đáp án. M5 và M6 cùng đạt **Recall@100 bằng 58,98%**. Trung bình trên mỗi playlist, 100 bài gợi ý đầu tiên tìm lại được khoảng 59% số bài bị ẩn.

## Kết quả

| Phương pháp | Recall@100 | Recall@10 | NDCG@10 | HR@10 | Độ phủ@100 | ms/truy vấn |
|---|---:|---:|---:|---:|---:|---:|
| M0 Most Popular | 6,76% | 0,96% | 0,0302 | 17,09% | 0,33% | 0,035 |
| M1 Item-KNN | 31,61% | 12,45% | 0,2242 | 47,47% | 20,41% | 0,478 |
| M2 Implicit ALS | 34,61% | 9,97% | 0,2143 | 49,37% | 18,59% | 2,049 |
| M3 Content Cosine | 38,84% | 26,63% | 0,2747 | 48,73% | 27,79% | 14,369 |
| M4 Two-Tower | 40,64% | 25,39% | 0,2804 | 56,33% | **36,54%** | 3,201 |
| M5 Hybrid RRF | **58,98%** | 30,23% | 0,3528 | 72,78% | 30,35% | 18,529 |
| M6 RRF + MMR | **58,98%** | **30,53%** | **0,3558** | **74,68%** | 30,35% | 18,145 |

M5 vượt M4, phương pháp đơn lẻ có Recall@100 cao nhất trên Test, khoảng 18,34 điểm phần trăm. M4 phủ 11.193 bài, so với 9.296 bài của M5 và M6 trên tổng số 30.633 bài.

M6 xếp lại 100 ứng viên M5 nên giữ nguyên Recall@100 và độ phủ@100. Số truy vấn có ít nhất một đáp án trong Top 10 tăng từ 115 lên 118 trên 158. Khoảng cách cosine trung bình giữa các cặp vector Emotion trong Top 10 (ILD@10) tăng nhẹ từ 0,3609 lên 0,3641. Chưa kiểm định ý nghĩa thống kê của các chênh lệch này. ILD phản ánh khoảng cách trong cùng không gian vector dùng để xếp lại, chưa đo cảm nhận đa dạng của người nghe.

## Quy trình và phạm vi diễn giải

- Chọn cấu hình bằng [341 truy vấn Validation](../validation/VALIDATION.md). Đã tái tạo các chỉ số xếp hạng và độ phủ của cả 7 mô hình trước khi khóa cấu hình lúc 16 giờ 08 phút 57 giây, giờ Việt Nam. Kết quả Test được lưu lúc 16 giờ 09 phút 29 giây cùng ngày. Không chỉnh tham số theo Test.
- M0 và M4 dùng Full Train. M1 và M2 học từ Warm Train. M3 dùng Emotion, Summary và Lyrics. M5 gộp M1–M4. M6 dùng λ = 0,90, cấu hình có NDCG@10 cao nhất trong các cấu hình tăng ILD@10 trên Validation khi Recall@100 giữ nguyên.
- Warm Test giữ 128/158 truy vấn (81,01%) và 2.472/2.876 lượt đáp án (85,95%). Đây là thống kê độ phủ của Warm. Mọi điểm trong bảng đều dùng đủ 158 truy vấn Full.
- M1 và M2 chỉ khai thác 12.377 bài có tương tác Warm trong danh mục 30.633 bài. Trên Full Test, 13 truy vấn thiếu seed thuộc Warm và 21 truy vấn không có đích thuộc Warm. Hai nhóm này có thể giao nhau. Có 65/2.876 lượt đích chưa từng xuất hiện trong Full Train (2,26%).
- Mỗi mô hình nhận 3 mã bài đầu vào. Loại mã bị cấm và bài trùng trước khi chấm. Các chỉ số xếp hạng lấy trung bình theo truy vấn, danh sách rỗng nhận 0. Thời gian đo từ lúc gợi ý tới khi lọc xong Top 100, không tính huấn luyện và chấm điểm. Sai khác nhỏ giữa các lần đo có thể do tải máy.
- V6 là holdout nội bộ trên danh mục cố định. Tổng hợp ban đầu có ảnh hưởng đến việc chọn nguồn. Playlist thể hiện đồng xuất hiện, chưa đại diện cho lịch sử nghe cá nhân. Quy trình tạo Emotion còn hạn chế về khả năng kiểm chứng theo [EDA của TV1](../../../reports/EDA.md).

## Hồ sơ thực nghiệm

Dữ liệu tại `419148d98d52a4f03ba10994c139d4a820778664`. [Cấu hình đã khóa](frozen_config.json) lưu thông số, mã kiểm tra tệp chương trình, manifest và [trọng số M4](frozen_m4.npz). [Kết quả gốc](full_test.json) chứa mã SHA-256 trùng với [mã cấu hình](frozen_config.sha256). [Chương trình đánh giá](../../final_eval.py) từ chối ghi đè kết quả đã lưu.

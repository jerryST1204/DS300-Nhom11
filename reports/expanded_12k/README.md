# Kết quả mở rộng đánh giá VieMuse 12k

## Quy mô đạt được

| Tập | Ban đầu | Bổ sung | Sau mở rộng | Mục tiêu |
|---|---:|---:|---:|---:|
| Validation nội bộ | 76 | 124 | 200 | 200 |
| Test nội bộ | 53 | 72 | 125 | 200 |
| Fresh Test ZingMP3 | 160 | 15 | 175 | 300 |
| Cold-start trong Test nội bộ | 5 | 8 | 13 | 50 |
| Hội thoại | 6 | 24 | 30 | 30 |

Cold-start ở đây là truy vấn có ít nhất một bài đích không xuất hiện trong Train đã khóa. Đây là tập con của Test. Fresh Test cũ có 111 truy vấn chứa bài đích Cold-start; đợt bổ sung có 9. Hai nhóm Cold-start có thể trùng với các nhóm truy vấn ở bảng trên.

## Phạm vi và kết quả

Mô hình, danh mục 12.728 bài và Train được giữ nguyên. Validation và Test bổ sung dùng playlist vốn thuộc hai phân vùng tương ứng, được tạo lại ba bài mẫu theo quy tắc băm cố định. Các tập bổ sung mang tính thăm dò vì phân vùng cũ đã được khảo sát. Test nội bộ chỉ bổ sung được 72 playlist đạt quy tắc, không đủ 200. Trong 125 truy vấn hiện có, 53 truy vấn ban đầu nằm trong bảng so sánh toàn bộ phương pháp; 72 truy vấn bổ sung được so sánh riêng giữa VieMuse và phiên bản trước.

Đợt thu mới kiểm tra 211 địa chỉ ZingMP3 còn lại trong danh sách sitemap chính thức sau khi loại địa chỉ đã dùng. 15 playlist đạt yêu cầu sau lọc. Điểm trên 15 truy vấn mới là NDCG@10 0,4880 và Recall@100 62,77% cho VieMuse, so với 0,4512 và 63,41% cho đối chứng. Khoảng bootstrap ghép cặp 95% của chênh lệch NDCG là [-0,0131; 0,0952], còn chứa 0. Kết quả đợt mới chưa đủ để xác nhận cải thiện riêng. Nên giữ kết quả 160 truy vấn cũ và báo riêng 15 truy vấn mới.

Một phép phân tích bổ sung dùng 114 playlist ZingMP3 đã lưu từ trước, không trùng ID với dữ liệu được loại trừ và có Jaccard dưới 0,9 với các tập đã kiểm tra. Đây là đánh giá hồi cứu, chưa loại trừ khả năng từng được khảo sát. Không cộng 114 vào Fresh Test. Kết quả hồi cứu VieMuse đạt NDCG@10 0,3953 và Recall@100 64,57%, đối chứng đạt 0,3263 và 67,33%.

Trên 13 truy vấn Cold-start nội bộ, Recall@100 tính riêng cho bài đích Cold-start đạt 36,67%. Trên 72 truy vấn Test nội bộ bổ sung, đối chứng đạt NDCG@10 0,2896 và Recall@100 55,93%; VieMuse đạt 0,3138 và 55,73%. Khoảng bootstrap ghép cặp 95% của chênh lệch NDCG là [-0,0161; 0,0633]. Trên 111 truy vấn Fresh cũ có bài đích Cold-start, đạt 63,06%; trên 9 truy vấn mới đạt 51,11%. Các nhóm có cách lấy mẫu khác nhau, không so sánh trực tiếp để suy ra cải thiện.

30 kịch bản hội thoại gồm 40 lượt vượt qua kiểm tra theo hợp đồng đã định. Có 25 lượt trả đủ gợi ý, 10 lượt thiếu bài theo điều kiện hiện có, 5 lượt yêu cầu làm rõ. Đây là kiểm thử chức năng, chưa phải đánh giá mức hài lòng của người nghe.

## Tệp kết quả

`results.json` lưu kết quả từng truy vấn nội bộ và Fresh mới. `paired_internal_supplement.json` lưu đối sánh Test bổ sung với phiên bản trước. `cold_results.json` lưu đánh giá Cold-start. `dialogue_30_verified.json` lưu kiểm tra hội thoại. `retrospective_results.json` lưu đối chứng hồi cứu. `protocol.json`, `internal_supplement.json` và `retrospective_plan.json` lưu cách chọn mẫu.

Các script ghi kết quả được khóa để tránh ghi đè. Có thể đọc trực tiếp JSON để đối chiếu. Quy tắc lấy mẫu và lệnh chạy nằm trong `scripts/expand_evaluation_12k.py`, `scripts/score_expanded_12k.py`, `scripts/score_cold_expanded_12k.py`, `scripts/evaluate_dialogue_30.py` và `scripts/score_retrospective_12k.py`.

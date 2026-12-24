# VieMuse — kiểm tra Mood

## Phạm vi
12.728 dòng Lyrics của tập Audio + Lyrics khớp chính xác theo ID với ma trận nguồn. Trong 14.594 dòng nguồn có 257 dòng lặp vector sau lần đầu. Có thể là nhiều phiên bản cùng lời. Không tự động xóa. Đối chiếu lại lời công khai bằng BGE-M3 kiểm tra khả năng tái tạo vector, chưa xác nhận trang nguồn ghi đúng lời hay phiên bản audio.

Mẫu gồm hai ca do nhóm nêu và 98 bài lấy ngẫu nhiên theo tám nhóm Top-1 cũ (seed 812). review100.csv dùng để phân tích sai lệch. Ghi chú chỉ dựa vào tiêu đề và dự đoán. Không dùng làm nhãn chuẩn. Mẫu này không đại diện cho tỷ lệ Mood toàn danh mục.

## Thử nghiệm
Điểm mới gồm 75% độ tương đồng giữa lời và mô tả Mood sau khi trừ trung bình tám điểm của bài, cộng 25% điểm trung bình của 32 bài gần nhất theo cosine trên 28 đặc trưng âm thanh, thuộc Train và khác nghệ sĩ đầu tiên. Audio chỉ chọn hàng xóm. Điểm chưa hiệu chỉnh thành xác suất. Thay đổi cả cách chuẩn hóa so với bản cũ nên cần đối chứng riêng với Mood từ lời.

| Cấu hình | NDCG@10 Validation | NDCG@10 Test |
|---|---:|---:|
| Text + Lyrics | 0,31227 | 0,31139 |
| Text + Lyrics + Audio | 0,30611 | 0,30422 |
| Thêm Mood chỉ từ lời | 0,30007 | 0,30193 |
| Thêm Mood cũ | 0,28168 | 0,29488 |
| Thêm Mood mới | 0,30349 | 0,30540 |

Giữ các mô hình đã huấn luyện trên danh mục đầy đủ, giới hạn ứng viên, bài mẫu và đáp án trong tập giao. Test đã được xem trước. Chênh lệch NDCG@10 so với cấu hình có Audio và không Mood có khoảng tin cậy 95% từ −0,00569 đến 0,00820. Ba nhóm Buồn, Hoài niệm và Lãng mạn chiếm 11.543 lượt Top-1. Trang nghiêm chỉ có 4. Giữ bản thử ngoài Web chính.

## Chấm nghe
Sao chép listen100_template.csv cho từng người trước khi xem dự đoán. Nghe đúng bản thu, chọn các cảm xúc nổi bật từ Buồn, Vui, Thư giãn, Năng động, Hoài niệm, Lãng mạn, Căng thẳng, Trang nghiêm. Ghi vào labels, ví dụ Buồn|Hoài niệm. Điền uncertain bằng 1 nếu chưa chắc hoặc không nghe được, 0 nếu chắc. Lưu CSV UTF-8. Chạy python scripts/score_mood_sheet.py duong_dan.csv từ gốc dự án. Chấm Top-2, bỏ dòng trống hoặc chưa chắc, chỉ xuất Macro F1 tám nhãn khi đủ support. Báo cáo riêng từng người. Không điều chỉnh trên mẫu này nếu dùng làm đánh giá cuối.

## Hướng nghiên cứu
[MERGE](https://arxiv.org/abs/2407.06060) nghiên cứu Audio và Lyrics với bốn vùng valence–arousal. Không thể chuyển thẳng thành tám nhãn của VieMuse. [Essentia](https://essentia.upf.edu/models.html) có các bộ phân loại Mood dựa trên MusiCNN. Cần tín hiệu âm thanh hoặc embedding tương thích. Nếu chỉ có 28 đặc trưng, ưu tiên thu nhãn nghe rồi so sánh hai bộ phân loại độc lập và kết hợp điểm trên Validation, tách theo nghệ sĩ.
Kết quả đối chiếu nguồn đạt 100/100 với cosine tối thiểu 0,99999887. Ba bài có ID gần nhất khác, trong đó một cặp trùng vector tuyệt đối. Không định danh bản thu chỉ bằng Lyrics. Đánh giá xếp hạng gồm 270 truy vấn Validation và 142 Test.

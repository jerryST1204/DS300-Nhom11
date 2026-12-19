# Độ phủ và độ thưa của Dataset V2

| Chỉ số | V1 | V2 Full |
|---|---:|---:|
| Playlist hợp lệ |150|2002|
| Cặp playlist–bài |2861|59596|
| Số playlist trung bình mỗi bài có tương tác |1.21|2.08|
| Bài xuất hiện đúng một lần |2011/2368 (84.92%)|18803/28665 (65.60%)|
| Lượt đích chưa thấy trong train, giữ nguyên đích V1 |169/232|33/232 (14.22%)|
| Lượt đích chưa thấy trong train, test riêng |169/232|1850/5054 (36.60%)|

Mục tiêu Full là 1.000–3.000 playlist, ít nhất 30.000 cặp, tối đa 40% bài xuất hiện một lần và tối đa 30% lượt đích mới. Trên 2.011 bài xuất hiện một lần ở V1, có 1635 ID xuất hiện lại trong ít nhất hai playlist và 72 ID không còn trong playlist sạch. Phép so sánh cố định đếm ID vắng mặt là chưa thấy. Đây là độ phủ, chưa đo chất lượng xếp hạng trên test.

## Đối chiếu nguồn

Đọc 2100 playlist thô từ [Zing MP3](https://zingmp3.vn/). Ưu tiên chủ đề Việt và nghệ sĩ có trong V1. Giữ thể loại Việt Nam hoặc V-Pop. Đã đối chiếu 1557 trang di động, chấp nhận 1463 trang khớp ít nhất 70% ID desktop. Bổ sung 27143 cặp trước lọc. Có 1242 danh sách vượt 20 bài trước lọc. Không đảm bảo đã lấy hết. Xem coverage.csv và collection.csv (trước khử playlist giống hệt). Thời lượng 0 nghĩa là chưa có thông tin.

## Nhãn và đối sánh

Trong 191 dòng, có 98 dòng lấy được ít nhất 35 từ từ phần lời công khai. Quyết định tự động và đối chiếu tiêu đề được ghi ở review_191.csv. Phân bố quyết định {'keep_vi': 102, 'keep_separate_version': 4, 'quarantine': 81, 'keep_en': 4}. Xem quarantine.csv cho các trường hợp còn thiếu căn cứ. Không dùng tên nghệ sĩ để kết luận mọi bài của họ đều bằng tiếng Việt. Bài song ngữ có tín hiệu Việt đủ mạnh được ưu tiên tiếng Việt. Đây là nhãn suy đoán, chưa có tập chuẩn để đo độ chính xác.

Căn cứ trên toàn danh mục {'vi_title_region_provisional': 27357, 'lyric_vi_or_bilingual': 788, 'matched_lyrics': 162, 'snippet_vi_or_bilingual': 269, 'reviewed_vi_title_artist_provisional': 10, 'vi_title_unaccented_GREY_D': 1, 'lyric_en': 78, 'lyrics_heuristic': 1968}. Ghép được 237 ID Zing với Huấn qua tên nghệ sĩ, tiêu đề, phiên bản và thời lượng. Giữ nguyên 73/78 liên kết cũ và 4/4 bí danh. Không dùng bản ghi Huấn riêng để tạo tương tác.

## So sánh trên validation

| Tập | Playlist train | Bài train | Cặp train | Mật độ | Truy vấn val/test dùng được | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|
|Full|1602|24526|47945|0.0977%|200/200|0.1695|
|2|1460|7976|31319|0.2689%|126/116|0.1302|
|3|1212|4220|23534|0.4601%|99/94|0.1067|
|5|659|1550|13419|1.3137%|70/60|0.0653|

Chọn k=2 trong ba cấu hình K-core. Lặp loại bài và playlist có bậc dưới k trên train đến hội tụ. Mật độ Full dùng toàn danh mục, K-core dùng số bài train còn hoạt động. Không so sánh trực tiếp Recall chỉ trên các truy vấn còn lại. Điểm trong bảng dùng cùng toàn bộ truy vấn và đích validation Full, truy vấn không tính được nhận 0. Mỗi playlist train đóng góp số bài trùng với đầu vào chia căn bậc hai độ dài. Cộng điểm theo bài, bỏ bài đã biết, lấy tối đa 100 bài có điểm dương. Đây là mốc tham khảo cho TV2.

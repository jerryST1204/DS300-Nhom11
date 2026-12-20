# Bàn giao TV1 · V6

Dùng duy nhất `load_data.py`. Huấn luyện lại từ đầu vì các playlist đã được chia lại. Không ghép ma trận hay mô hình đã huấn luyện từ phiên bản trước.

```python
from load_data import load_catalog, load_split, load_lyrics

tracks, vectors, masks = load_catalog()
matrices, playlist_ids, queries = load_split()
train = matrices["train"]
validation = [q for q in queries if q["split"] == "val"]
test = [q for q in queries if q["split"] == "test"]
song_id = {r["track_id"]: i for i, r in enumerate(tracks)}
lyric_ids, lyrics = load_lyrics()
lyric_row = {t: j for j, t in enumerate(lyric_ids)}
```

Mỗi hàng ma trận tương ứng một mã trong `playlist_ids[split]`. Cột theo `song_id`. Mỗi ô 1 biểu thị bài có mặt trong playlist. Chỉ dùng train để tính độ phổ biến, đồng xuất hiện và học mô hình. Chọn tham số trên validation rồi khóa trước khi đánh giá test.

Với mỗi truy vấn, đưa `seed_ids` vào mô hình, loại `excluded_ids` khỏi danh sách gợi ý rồi so với `target_ids`. Các mã trên đều là chuỗi `track_id`. Ma trận val và test chứa cả đáp án. Không dùng toàn bộ hàng làm đầu vào.

Full dùng chung để so sánh các mô hình. `load_split("warm")` và `load_split(2)`, `load_split(3)`, `load_split(5)` dùng cho phân tích bổ sung. `"selected"` trỏ tới k=2 đặt trước. Báo cáo số truy vấn và số lượt đích giữ được theo [EDA](reports/EDA.md).

Tra `vectors["emotion"][i]` và `vectors["summary"][i]` bằng chỉ số bài i sau khi kiểm tra mask tương ứng. Với lời bài hát dùng `lyrics[lyric_row[t]]` khi mã bài t có trong từ điển. `masks["lyrics"]` theo thứ tự danh mục. Bài thiếu vector cần dùng đặc trưng khác. Các loại vector có cùng số chiều nhưng chưa được căn chỉnh để so trực tiếp.

Thông tin hiển thị lấy từ tracks và page_url nếu có. Dùng demo_90_10.json cho danh sách demo. Khi cần nhãn đã rà, nối language_review.csv theo track_id và đọc review_language. Bài ngoài bảng chưa qua đợt rà này.

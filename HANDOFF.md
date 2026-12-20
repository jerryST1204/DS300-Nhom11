# Bàn giao TV1 · V6

**TV1 sẽ tiếp tục bổ sung Genre (`genre`) và Release Year (`release_year`) sau khi bàn giao.** Bản hiện tại mới có dữ liệu cho một phần danh mục. TV2 có thể bắt đầu ngay và cần xử lý được các ô trống. Đợt cập nhật này sẽ giữ nguyên mã bài hát, các tập train/validation/test và cách gọi `load_data.py`.

## Quy tắc đánh giá đã chốt

Chạy `python -B scripts/validate.py` trước khi huấn luyện và trước khi đánh giá cuối. Lệnh này đối chiếu mã playlist, thứ tự, đầu vào và đáp án của 158 truy vấn Full với bản V6 tại `01ec8dd`, kể cả khi đã tạo lại manifest. Nếu sai lệch, dừng đánh giá và kiểm tra lại bản dữ liệu.

Dùng 3.285 playlist train để học và 341 truy vấn validation để chọn mô hình, tham số và điểm dừng. Lưu cấu hình đã chọn trước khi tính điểm trên 158 truy vấn test. Giữ nguyên bộ truy vấn cho mọi phương pháp, kể cả khi một phương pháp không gợi ý được bài nào. Không dùng điểm test để chỉnh lại cấu hình.

Dùng duy nhất `load_data.py`. Huấn luyện lại từ đầu vì các playlist đã được chia lại. Không ghép ma trận hay mô hình đã huấn luyện từ phiên bản trước.

```python
from load_data import load_catalog, load_split, song_index

tracks, vectors, masks = load_catalog()
matrices, playlist_ids, queries = load_split()
train = matrices["train"]
validation = [q for q in queries if q["split"] == "val"]
test = [q for q in queries if q["split"] == "test"]
song_id = song_index(tracks)
i = song_id[validation[0]["seed_ids"][0]]
features = {k: v[i] for k, v in vectors.items() if masks[k][i]}
```

Mỗi hàng ma trận tương ứng một mã trong `playlist_ids[split]`. Cột theo `song_id`. Mỗi ô 1 biểu thị bài có mặt trong playlist. Chỉ dùng train để tính độ phổ biến, đồng xuất hiện và học mô hình. Chọn tham số trên validation rồi khóa trước khi đánh giá test.

Với mỗi truy vấn, đưa `seed_ids` vào mô hình, loại `excluded_ids` khỏi danh sách gợi ý rồi so với `target_ids`. Các mã trên đều là chuỗi `track_id`. Ma trận val và test chứa cả đáp án. Không dùng toàn bộ hàng làm đầu vào.

Full dùng chung để so sánh các mô hình. `load_split("warm")` và `load_split(2)`, `load_split(3)`, `load_split(5)` dùng cho phân tích bổ sung. `"selected"` trỏ tới k=2 đặt trước. Báo cáo số truy vấn và số lượt đích giữ được theo [EDA](reports/EDA.md).

Tra `vectors["emotion"][i]` và `vectors["summary"][i]` bằng chỉ số bài i sau khi kiểm tra mask tương ứng. Với lời bài hát dùng `vectors["lyrics"][i]` khi mask tương ứng là True. `masks["lyrics"]` theo thứ tự danh mục. Bài thiếu vector cần dùng đặc trưng khác. Các loại vector có cùng số chiều nhưng chưa được căn chỉnh để so trực tiếp.

Thông tin hiển thị lấy từ tracks và page_url nếu có. Dùng demo_90_10.json cho danh sách demo. Khi cần nhãn đã rà, nối language_review.csv theo track_id và đọc review_language. Bài ngoài bảng chưa qua đợt rà này.

## Metadata

Thời lượng tính bằng giây. Ô trống là thiếu thông tin. Xem duration_basis để biết nguồn. Với url_basis bằng video_id, liên kết dẫn tới YouTube theo mã video của Huấn. Nếu chỉ hiển thị Zing, lọc url_basis bằng zing. Ẩn nút nghe khi thiếu page_url. Hiển thị “Chưa rõ nghệ sĩ” khi thiếu artist và không dùng giá trị này để tính tương đồng. duplicate_group dùng để rà các bản trùng tên, không thay track_id trong đánh giá.

## Đồng bộ theo bài hát

Mỗi dòng trong `data/processed/id_map.csv` ứng với một song_id. Hàm `song_index(tracks)` nhận mã chính, mã Huấn và mã Zing cũ trong aliases.csv. Giữ nguyên phân biệt chữ hoa và chữ thường. Dùng cùng chỉ số i cho tracks[i], vectors[k][i], masks[k][i] và cột train[:, i]. Giá trị mask False biểu thị thiếu đặc trưng. Không dùng hàng 0 như dữ liệu thật.

Gọi `load_catalog()` để nhận `vectors["audio"]` kích thước 30.633 × 28. Chỉ dùng hàng i khi `masks["audio"][i]` là True. Các cột theo AUDIO_COLUMNS đã chuẩn hóa theo train Full rồi chuẩn hóa L2. Khi không có audio ở đầu vào hoặc ứng viên, bỏ thành phần này và chuẩn hóa lại trọng số các thành phần còn dùng được. Giữ đủ 158 truy vấn test. Tham số audio_csv chỉ dành cho đọc giá trị thô theo mã đã biết, không dùng thay cho bản đã chuẩn hóa khi thực nghiệm.

237 bài có cả hai mã. 1.968 bài riêng của Huấn vẫn có thể được gợi ý bằng nội dung, chưa có tương tác train. Không ghép thêm theo tên bài hoặc tự tạo lượt nghe.

## Thử nghiệm bổ sung metadata

Dùng artist_normalized để hiển thị tên đã chuẩn hóa Unicode NFC, khoảng trắng, dấu phẩy và tên lặp trong cùng dòng. Giữ artist gốc để đối chiếu. Không đồng nhất nghệ danh khác nhau. Genre có thể chứa nhiều nhãn phân cách bởi ` | `, gồm cả nhãn chủ đề của Zing. release_year là năm công bố trên Zing theo datePublished, chưa xác nhận năm phát hành đầu tiên. Ô trống là chưa có bằng chứng. Không lọc cứng theo hai trường này khi độ phủ còn thấp.

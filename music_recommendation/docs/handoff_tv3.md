# Bàn giao TV2 cho TV3

TV2 nhận danh sách mã bài và trả danh sách xếp hạng M6. TV3 xử lý hội thoại, tìm mã bài, tra thông tin hiển thị và giải thích gợi ý. TV2 không nhận văn bản tự do.

## 1. Kiểm tra sau khi nhận nhánh

Dùng gói `TV2-V6-kiem-chung.zip`. Chọn đúng phiên bản theo mục đích trình bày.

| Mục đích | Khởi tạo | Kết quả có thể trích dẫn |
|---|---|---|
| Đối chiếu bảng Test | `MusicRecommender()` | Recall@100 trên 158 truy vấn Test là 58,98% |
| Minh họa hai trường mới | `MusicRecommender(metadata_variant="m4")` | Recall@100 trên 341 truy vấn Validation là 59,68%. Chưa có Test độc lập |

Hiển thị `model.version_label` cạnh kết quả. `model.metadata_variant` cho biết bản đã chọn. Cả hai đều trả về thứ tự M6. TV3 có thể giữ nguyên cách đọc `suggest()`.

Nếu nhận ZIP riêng của TV2, hãy giải nén vào thư mục gốc của bản TV1 `27a0b04` có sẵn dữ liệu V6. Sau khi giải nén, `tv2/`, `data/` và `load_data.py` phải nằm cùng cấp. ZIP chỉ chứa `tv2/` và `inspect_data.py`. Các lệnh bên dưới chạy được cả khi không có Git.

Chạy ở thư mục gốc với Python 3.12 x64, đã kiểm tra trên 3.12.16. Bộ thư viện cố định cho TV2 cần Python từ 3.12. Nếu đã có môi trường tương thích thì bỏ qua lệnh cài.

~~~powershell
python -m pip install -r tv2/requirements-tested.txt
python -m pip check
python -B scripts/validate.py
python -B -m tv2.verify
python -X utf8 -B -m tv2.recommender
python -X utf8 -B -m tv2.recommender --metadata-variant m4
~~~

Hai bước kiểm tra đối chiếu dữ liệu V6 và hồ sơ đã khóa. Hai lệnh cuối lấy ba mã đầu trong `data/processed/demo_90_10.json` rồi in phiên bản và năm gợi ý. Danh sách demo dùng để chọn đầu vào. Tầng tìm ứng viên vẫn dùng danh mục Full. TV3 cần phân biệt tỷ lệ 90/10 của demo với phân phối của kết quả.

## 2. Tích hợp

~~~python
from tv2.recommender import MusicRecommender

# Khởi tạo một lần khi dịch vụ khởi động. Giữ lại đối tượng cho các lượt sau.
model = MusicRecommender()

rows = model.suggest(["ZZ909ZEI", "Z69FIDW9", "Z6708WAZ"], top_k=10)
for row in rows:
    print(row["rank"], row["title"], row["artist"], row["genre"], row["release_year"])
~~~

- Dùng `model.recommend(seed_ids, top_k=100)` khi chỉ cần danh sách ứng viên. Mỗi kết quả gốc gồm `track_id` chuẩn, `rank` từ 1 và `score` là điểm chọn của MMR. Điểm có thể âm, không phải xác suất. Giữ thứ tự theo `rank`.
- Dùng `model.suggest(seed_ids, top_k=10)` khi hiển thị. Hàm giữ nguyên thứ tự và bổ sung `title`, `artist`, `zing_url`, `genre` và `release_year`. Khi không có dữ liệu, ẩn trường tương ứng.
- `metadata()` bổ sung thông tin hiển thị. `genre` là danh sách nhãn thể loại hoặc chủ đề, thiếu thì trả về `[]`. `release_year` là năm công bố trên Zing dạng số nguyên hoặc `None`. Không suy ra năm phát hành gốc. Có thể ẩn các trường trống. Chỉ bản thử nghiệm có `metadata_variant` dùng hai trường này để xếp hạng.
- Đầu vào là list hoặc tuple mã phân biệt hoa thường. Bộ đọc nhận cả bí danh có trong ánh xạ V6, loại mã trùng sau quy đổi và loại bài đầu vào khỏi kết quả. Đánh giá chính thức sử dụng đúng 3 bài.
- Danh sách rỗng trả về `[]`. Khi thiếu bài, giao diện nên mời người dùng chọn bài. Sai dạng danh sách gây `TypeError`. Mã lạ hoặc `top_k` ngoài các số nguyên từ 1 đến 100 gây `ValueError`. Yêu cầu người dùng xác nhận lại bài khi không tìm được mã.
- Ẩn nút nghe nếu `zing_url` trống. Có thể giải thích chung rằng hệ thống kết hợp độ giống nội dung và các bài thường xuất hiện cùng nhau trong playlist. Tránh khẳng định một lý do cụ thể cho từng bài nếu không có bằng chứng.
- TV2 nạp lại Item-KNN và ALS nếu tệp đi kèm khớp dữ liệu và cấu hình. Khi `model.precomputed` là `False`, TV2 đã phải dựng lại hai mô hình từ Warm Train. Giữ đối tượng trong suốt phiên chạy. Thời gian trong bảng Test chỉ đo từng truy vấn sau khởi tạo.
- Không cần thư mục `exports/`, không cần chạy lại các thí nghiệm. Nếu dữ liệu V6 thay đổi, đối chiếu với TV1 trước khi dùng lại trọng số. Không xóa hồ sơ Test để chạy lại.

## 3. Giải thích từng bài

```python
rows = model.suggest(["ZZ909ZEI", "Z69FIDW9", "Z6708WAZ"], top_k=10, explain=True)
for row in rows:
    print(row["title"], row["reason"])
```

Hiển thị `reason` cho người dùng. Dùng `evidence` khi cần đối chiếu. `source_ranks` chỉ ghi các nguồn M1–M4 có bài trong Top 100 sau khi loại bài đầu vào và mã trùng. `rrf_rank` và `rrf_score` là hạng và điểm M5 trước MMR. `rank` và `score` thuộc M6. Điểm không phải xác suất người dùng thích bài.

`matched_genres` là các nhãn trùng với ít nhất một bài đầu vào. Đây là thông tin đối chiếu, không chứng minh hệ thống chọn bài vì thể loại. Không suy đoán tâm trạng. Bỏ `explain=True` để giữ đầu ra cũ. Có thể chạy thử với `python -X utf8 -B -m tv2.recommender --metadata-variant m4 --explain`.

## 4. Kiểm tra tích hợp

Để thử mô hình dùng thể loại và năm công bố, thay dòng khởi tạo bằng `model = MusicRecommender(metadata_variant="m4")`. Giao diện vẫn nhận kết quả M6. Gắn nhãn “Thử nghiệm Validation” cho bản này. Điểm Test đã công bố chỉ áp dụng cho `MusicRecommender()`. Xem [so sánh](../results/metadata/README.md).

Chạy `python -X utf8 -B -m unittest tv2.tests.integration -v` để kiểm tra hai mô hình thật. Sau đó nhập cùng ba bài vào giao diện và đối chiếu mã, thứ hạng Top 10 với `suggest()`. URL trống cần ẩn nút nghe. Nếu tên và nghệ sĩ giống nhau nhưng mã khác, kiểm tra phiên bản bài hát trước khi gộp. Nếu TV3 xếp hạng lại, giữ riêng thứ tự TV2 để đối chiếu. Điểm trong [bảng Test](../results/test/TEST.md) chỉ áp dụng cho đầu ra TV2 đã khóa.

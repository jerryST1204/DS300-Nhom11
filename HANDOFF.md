# Bàn giao dữ liệu V6 từ TV1 cho TV2

**TV2 có thể bắt đầu ngay với Full.** Việc đầu tiên là chạy kiểm tra dữ liệu, viết quy trình đánh giá trên validation và chạy Most Popular làm mốc so sánh. Ba việc này cùng Item-KNN và ALS chỉ cần ma trận tương tác.

**TV1 đã cập nhật Genre và Release Year.** Có 25.909 bài có nhãn thể loại hoặc chủ đề và 26.493 bài có năm công bố trên Zing. Mã bài, ma trận, embedding, truy vấn và giao diện đọc dữ liệu giữ nguyên. TV2 có thể tiếp tục dùng mô hình chỉ dựa trên tương tác.

## 1. Nhận dữ liệu và chạy thử

Dùng Python 3.11 trở lên. Nếu đã có bản V6, vào thư mục dự án và chạy từ dòng cài thư viện. Khi clone mới, dùng các lệnh sau.

```sh
git clone --branch tv1-data https://github.com/jerryST1204/DS300-Nhom11.git
cd DS300-Nhom11
python -m pip install -r requirements.txt
python -B scripts/validate.py
python -B load_data.py
git rev-parse HEAD
```

Kiểm tra hai dòng PASS và kích thước train Full `(3285, 30633)`. Lưu mã commit cùng kết quả từng lần chạy. Có thể tạo nhánh riêng bằng `git switch -c tv2-models`. Dữ liệu đã được dựng sẵn. Không cần thu lại dữ liệu, chạy Ollama hay tải MP3.

## 2. Phân công trong thời gian bàn giao

| TV1 tiếp tục làm | TV2 có thể làm song song |
|---|---|
| Đã bổ sung thể loại và năm công bố, kiểm tra độ phủ | Viết hàm đánh giá và chạy Most Popular |
| Hoàn thiện biểu đồ EDA và phần dữ liệu trong báo cáo ACL | Triển khai Item-KNN và Implicit ALS |
| Kiểm chứng Emotion, thử nhãn Mood nếu còn thời gian | Thử Content Cosine, Two-Tower và kết hợp kết quả |

TV1 giữ nguyên `track_id`, `song_id`, thứ tự 30.633 bài, ma trận tương tác, các tập chia, truy vấn, embedding hiện có và giao diện `load_data.py`. Mood chưa có trong dữ liệu bàn giao.

**Khi TV1 thông báo đã cập nhật**, lưu các thay đổi đang làm trên nhánh riêng rồi chạy `git fetch origin`, xem `git diff HEAD...origin/tv1-data --stat` và dùng `git merge origin/tv1-data` để nhận bản cập nhật. Chạy lại kiểm tra, ghi mã commit mới. Mô hình chỉ dùng ma trận tương tác có thể giữ nguyên khi tập chia không đổi. Mô hình dùng trường vừa cập nhật cần dựng lại đặc trưng và đánh giá lại trên validation trước khi chốt.

## 3. Lộ trình đề xuất cho TV2

| Thứ tự | Phương pháp | Đầu vào và việc cần làm |
|---|---|---|
| M0 | Most Popular | Xếp hạng theo số playlist train chứa bài |
| M1 | Item-KNN | Tính độ tương đồng giữa các cột train, tổng hợp từ bài đầu vào |
| M2 | Implicit ALS | Học vector bài từ train, suy ra vector playlist mới chỉ từ các bài đầu vào |
| M3 | Content Cosine | Tính cosine riêng cho mỗi loại vector khả dụng rồi kết hợp điểm |
| M4 | Two-Tower dựa trên nội dung | Học biểu diễn cho nhóm bài đầu vào và bài ứng viên từ đặc trưng nội dung, tạo cặp học từ train |
| M5–M6 | Hybrid RRF, sau đó thử MMR | Gộp danh sách xếp hạng rồi đo đánh đổi giữa độ chính xác và đa dạng |

M1–M4 tương ứng bốn nhóm phương pháp của môn học. Đây là danh sách cần triển khai. TV1 bàn giao dữ liệu và bộ đọc. Đầu ra tầng 1 dự kiến gồm tối đa 100 mã bài duy nhất kèm điểm và thứ hạng để TV3 xếp hạng lại.

## 4. Quy tắc đánh giá đã chốt

Chạy `python -B scripts/validate.py` trước khi huấn luyện và trước khi đánh giá cuối. Lệnh này đối chiếu mã playlist, thứ tự, đầu vào và đáp án của 158 truy vấn Full với bản V6 tại `01ec8dd`, kể cả khi đã tạo lại manifest. Nếu sai lệch, dừng đánh giá và kiểm tra lại bản dữ liệu.

Dùng 3.285 playlist train để học và 341 truy vấn validation để chọn mô hình, tham số và điểm dừng. Lưu cấu hình đã chọn trước khi tính điểm trên 158 truy vấn test. Giữ nguyên bộ truy vấn cho mọi phương pháp, kể cả khi một phương pháp không gợi ý được bài nào. Không dùng điểm test để chỉnh lại cấu hình.

Ưu tiên Recall@100 cho tầng tìm ứng viên. Báo cáo thêm Recall@10, NDCG@10, Hit Rate@10, độ phủ danh mục và thời gian phản hồi. Tính trung bình các chỉ số xếp hạng theo từng truy vấn. Truy vấn không có gợi ý nhận điểm 0. So sánh trên cùng tập ứng viên Full và cùng quy tắc loại bài đầu vào. Khi thử bỏ từng loại đặc trưng, chọn cấu hình trên validation.

## 5. Đọc dữ liệu

Dùng `load_data.py`. Khi chuyển từ bản trước V6, huấn luyện lại từ đầu vì các playlist đã được chia lại. Không ghép ma trận hay mô hình đã huấn luyện từ phiên bản trước.

```python
from load_data import load_catalog, load_split, song_index

tracks, vectors, masks = load_catalog()
matrices, playlist_ids, queries = load_split()
train = matrices["train"]
validation = [q for q in queries if q["split"] == "val"]
song_id = song_index(tracks)
i = song_id[validation[0]["seed_ids"][0]]
features = {k: v[i] for k, v in vectors.items() if masks[k][i]}
```

Mỗi hàng ma trận tương ứng một mã trong `playlist_ids[split]`. Cột theo `song_id`. Mỗi ô 1 biểu thị bài có mặt trong playlist. Chỉ dùng train để tính độ phổ biến, đồng xuất hiện và học mô hình. Chọn tham số trên validation rồi khóa trước khi đánh giá test.

Với mỗi truy vấn, đưa `seed_ids` vào mô hình, loại `excluded_ids` khỏi danh sách gợi ý rồi so với `target_ids`. Các mã trên đều là chuỗi `track_id`. Ma trận val và test chứa cả đáp án. Không dùng toàn bộ hàng làm đầu vào.

Full dùng chung để so sánh các mô hình. `load_split("warm")` và `load_split(2)`, `load_split(3)`, `load_split(5)` dùng cho phân tích bổ sung. `"selected"` trỏ tới k=2 đặt trước. Báo cáo số truy vấn và số lượt đích giữ được theo [EDA](reports/EDA.md).

Tra `vectors["emotion"][i]` và `vectors["summary"][i]` bằng chỉ số bài i sau khi kiểm tra mask tương ứng. Với lời bài hát dùng `vectors["lyrics"][i]` khi mask tương ứng là True. `masks["lyrics"]` theo thứ tự danh mục. Bài thiếu vector cần dùng đặc trưng khác. Các loại vector có cùng số chiều nhưng chưa được căn chỉnh để so trực tiếp.

Thông tin hiển thị lấy từ tracks và page_url nếu có. Dùng demo_90_10.json cho danh sách demo. Khi cần nhãn đã rà, nối language_review.csv theo track_id và đọc review_language. Bài ngoài bảng chưa qua đợt rà này.

## 6. Độ phủ và giới hạn cần báo cáo

| Dữ liệu | Phạm vi sử dụng |
|---|---|
| Train Full | 70.549 cặp, 25.476 bài có tương tác, 13.099 bài chỉ xuất hiện một lần (51,42%) |
| Test Full | 158 playlist, 3 bài đầu vào mỗi playlist, 2.876 lượt đáp án. Có 65 lượt chưa gặp trong train (2,26%) |
| Emotion | 30.633 bài, 1.024 chiều. Chưa có xác nhận cảm xúc độc lập |
| Audio | 4.880 bài, 28 chiều. Có 49 truy vấn test thiếu audio ở toàn bộ đầu vào |
| Lyrics và Summary | Lần lượt 2.186 và 2.193 bài, mỗi loại 1.024 chiều. Có 129 truy vấn test thiếu lyrics ở toàn bộ đầu vào |

Full là holdout nội bộ trên danh mục cố định. Playlist phản ánh sự đồng xuất hiện, chưa chứng minh lịch sử nghe cá nhân. Cách chọn nguồn ban đầu có dùng thống kê tổng hợp. Không suy rộng kết quả sang nguồn độc lập. Tỷ lệ 90/10 Việt–Anh chỉ áp dụng cho demo. Xem [EDA](reports/EDA.md), [thống kê từng tập](reports/stats.json) và [quy trình thu thập](source/README.md).

## 7. Metadata

Thời lượng tính bằng giây. Ô trống là thiếu thông tin. Xem duration_basis để biết nguồn. Với url_basis bằng video_id, liên kết dẫn tới YouTube theo mã video của Huấn. Nếu chỉ hiển thị Zing, lọc url_basis bằng zing. Ẩn nút nghe khi thiếu page_url. Hiển thị “Chưa rõ nghệ sĩ” khi thiếu artist và không dùng giá trị này để tính tương đồng. duplicate_group dùng để rà các bản trùng tên, không thay track_id trong đánh giá.

## Đồng bộ theo bài hát

Mỗi dòng trong `data/processed/id_map.csv` ứng với một song_id. Hàm `song_index(tracks)` nhận mã chính, mã Huấn và mã Zing cũ trong aliases.csv. Giữ nguyên phân biệt chữ hoa và chữ thường. Dùng cùng chỉ số i cho tracks[i], vectors[k][i], masks[k][i] và cột train[:, i]. Giá trị mask False biểu thị thiếu đặc trưng. Không dùng hàng 0 như dữ liệu thật.

Gọi `load_catalog()` để nhận `vectors["audio"]` kích thước 30.633 × 28. Chỉ dùng hàng i khi `masks["audio"][i]` là True. Các cột theo AUDIO_COLUMNS đã chuẩn hóa theo train Full rồi chuẩn hóa L2. Khi không có audio ở đầu vào hoặc ứng viên, bỏ thành phần này và chuẩn hóa lại trọng số các thành phần còn dùng được. Giữ đủ 158 truy vấn test. Tham số audio_csv chỉ dành cho đọc giá trị thô theo mã đã biết, không dùng thay cho bản đã chuẩn hóa khi thực nghiệm.

237 bài có cả hai mã. 1.968 bài riêng của Huấn vẫn có thể được gợi ý bằng nội dung, chưa có tương tác train. Không ghép thêm theo tên bài hoặc tự tạo lượt nghe.

## Sử dụng metadata

Dùng artist_normalized để hiển thị tên đã chuẩn hóa Unicode NFC, khoảng trắng, dấu phẩy và tên lặp trong cùng dòng. Giữ artist gốc để đối chiếu. Không đồng nhất nghệ danh khác nhau. Genre có thể chứa nhiều nhãn phân cách bởi ` | `, gồm cả nhãn chủ đề của Zing. release_year là năm công bố trên Zing theo datePublished, chưa xác nhận năm phát hành đầu tiên. Ô trống là chưa có bằng chứng. Xử lý giá trị trống riêng. Chuyển release_year sang số khi có giá trị.

## Tài liệu cuối kỳ

- [EDA và 10 biểu đồ](reports/EDA.md) có số liệu cho slide và báo cáo.
- Chèn `\input{reports/data_acl.tex}` vào phần nội dung báo cáo ACL tiếng Việt, dùng trình biên dịch hỗ trợ tiếng Việt.
- [Mood thử nghiệm](reports/review/mood_pilot.csv) chỉ dùng cho phân tích. Không coi nhãn suy từ playlist train là cảm xúc đã xác minh. Các mô hình chính tiếp tục dùng Full.
- Chạy `python -B scripts/eda.py` để dựng lại hình và nhãn. Chạy `python -B scripts/audit.py` để kiểm tra Emotion trên validation.


---

# Bàn giao TV3

Nhánh `codex/tv3-model` chứa mô hình hội thoại và Web Local. Dữ liệu V6 và mã TV2 được giữ nguyên.

- Chạy `run_test_web.bat` ở thư mục gốc, mở [localhost](http://127.0.0.1:8765).
- Xem [hướng dẫn](LOCAL_TEST_GUIDE.md), [API TV3](tv3/README.md), [kết quả cuối](tv3/results/FINAL_AUDIT.md).
- Dùng `MusicEngine(adaptive=True)` để định tuyến tùy chọn. Truyền `generate=None` để chạy offline. Mỗi người dùng cần một `engine.session()` riêng.
- Mặc định ưu tiên kết quả xác định. Qwen và BGE-M3 cần Ollama local; khi thiếu Qwen, xếp hạng quay về kết quả xác định.
- Xem `tv3/results/benchmark`, `regression`, `evaluation` và `bug_registry.csv` để kiểm tra từng lượt.
- Giới hạn quan trọng gồm dữ liệu mood và ngôn ngữ chưa được xác minh đầy đủ, tìm kiếm ngữ nghĩa theo shortlist và thiếu đánh giá relevance của người nghe.

## Bàn giao TV3 sau kiểm chứng

Nhánh `codex/tv3-model` giữ nguyên dữ liệu V6 và API TV2. Chạy `run_test_web.bat` từ thư mục gốc. Xem [hướng dẫn local](LOCAL_TEST_GUIDE.md), [kiểm toán](tv3/results/FINAL_AUDIT.md) và [thiết kế đánh giá](tv3/results/RESEARCH_NOTES.md). M7 là mặc định. Hybrid, BGE và M8–M10 là tùy chọn thử nghiệm. Chưa có nhãn người nghe thực để xác nhận mức độ phù hợp cá nhân.

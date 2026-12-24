# Kiểm chứng đặc trưng Emotion trên ZingMP3 V7

## Kết luận sử dụng

Tên phù hợp cho đặc trưng hiện tại là **Song Text Embedding** (vector văn bản bài hát). Tên khóa trong mã vẫn là `emotion`. Có bằng chứng về thông tin tên bài và ca sĩ, nhưng chưa có cơ sở coi toàn bộ 28.665 bài đã được gán cảm xúc. Không dùng ILD trên vector này để tuyên bố đa dạng cảm xúc.

Danh mục hiện chỉ có ID bài ZingMP3. Một phần vector kế thừa vẫn chứa tín hiệu từ mô tả của nguồn cũ. Để tách hẳn nguồn đó, tạo bản đặc trưng có thể tái lập từ tên bài và ca sĩ Zing, giữ riêng bản đối chứng và huấn luyện lại Two-Tower. So sánh trên validation trước khi thay bản đang phục vụ. Khi đổi vector, cần chấm lại Content Cosine, RRF, MMR và ILD. Không cần thay ma trận tương tác vì danh mục giữ nguyên.

## Truy nguồn và kiểm tra tái tạo

- Đối chiếu ID và toàn bộ giá trị 28.665 dòng với bản V4 trong Git tại `6ec3503734571e8af169a678f40f827f33bdab8f`. Các dòng khớp tuyệt đối. Manifest V4 ghi BGE-M3. README V4 ghi nhận kế thừa từ V2. Chưa tìm thấy bộ tạo gốc V2 trong mã đã rà.
- Tái tạo bằng Ollama BGE-M3 cục bộ, chuẩn hóa L2, yêu cầu sai số tuyệt đối lớn nhất trên 1.024 chiều không quá 0,00001. Xem định danh mô hình trong [trace.json](trace.json).
- Trong 28.428 bài không có liên kết mô tả cũ, 512/512 bài chọn ngẫu nhiên với seed 42 khớp mẫu `Bài hát: {title}. Ca sĩ: {artist}.`. Chưa tái tạo từng bài ngoài mẫu. Đây là bằng chứng thực nghiệm về đầu vào, không chứng minh đầy đủ quy trình gốc.
- Đã kiểm tra riêng cả 237 mã Zing có liên kết trước đây. 236 vector khớp khi nối thêm ` Cảm xúc: {emotion_summary}`. Đúng 236 ID này có Summary hợp lệ ở V4. CSV lịch sử ghi Qwen2.5:3B và trạng thái `ok`. Bài Thanh Xuân (ZW9D6DB0) có trạng thái `neutral_fallback` và khớp mẫu chỉ gồm tiêu đề và ca sĩ.
- Summary đang dùng ở V7 được tạo riêng từ tên bài, nghệ sĩ, thể loại và năm có sẵn. Summary này khác mô tả cảm xúc trong CSV lịch sử. Việc thay Summary ở V7 giữ nguyên các vector Emotion kế thừa.

## Chất lượng kỹ thuật và trùng lặp

Có 28.665 vector, mỗi vector gồm 1.024 giá trị. Không có dòng rỗng, NaN, vô cực hoặc sai chuẩn L2 ở dung sai 0,0001. Có 28.495 vector phân biệt. [163 nhóm trùng](duplicates.csv) chứa 333 ID. Mọi nhóm đều trùng cả tiêu đề lẫn nghệ sĩ. Chưa đủ bằng chứng để gộp các bản ghi âm.

## So sánh trên 341 truy vấn validation

Giữ ba bài mẫu mỗi truy vấn và tìm trong toàn danh mục. Dưới đây là kết quả riêng của **Content Cosine**, lấy trung bình theo playlist.

| Đặc trưng | NDCG@10 | Recall@100 |
|---|---:|---:|
| Emotion | 0,34241 | 46,47% |
| Summary | 0,35390 | 45,41% |
| Emotion + Summary (50/50) | 0,36024 | 47,51% |
| Emotion + Summary + Lyrics (45/45/10) | 0,35944 | 47,53% |

Trên 50.000 cặp bài lấy mẫu với seed 42, tương quan Pearson giữa hai dãy điểm cosine là 0,7315 và Spearman là 0,7013. Hai danh sách gợi ý riêng lẻ có trung bình 56,86% bài trùng ở Top 10 và 49,27% ở Top 100. Việc kết hợp đem lại điểm quan sát cao hơn từng đặc trưng riêng. Các kết quả này không xác định phần tăng do cảm xúc.

## Kiểm tra tín hiệu chủ đề

Áp dụng từ khóa tên playlist như trong `scripts/eda.py` cho validation và loại danh sách giới thiệu nghệ sĩ. Có 13 playlist có một nhãn phù hợp, gồm 7 thư giãn, 4 buồn và 2 vui. Với mỗi bài, so sánh cosine trung bình với các bài cùng nhãn và khác nhãn ở playlist khác. Loại bài cùng playlist gốc, chung nghệ sĩ và bài đối chiếu thuộc cả hai nhóm. Lấy trung bình theo bài rồi theo playlist.

Chênh lệch cùng nhãn trừ khác nhãn đạt +0,00117 với Emotion và −0,00060 với Summary. Chỉ 8/13 playlist có chênh lệch dương với Emotion. Mẫu nhỏ, nhãn suy từ tiêu đề và các playlist có thể chia sẻ bài. Chưa có điểm chấm cảm xúc độc lập từ người nghe.

## Tái lập

Từ thư mục gốc `music-recommendation`, chạy `python -m scripts.audit_emotion_v7` để tái tạo [audit.json](audit.json) và CSV. Trong `val_means`, mỗi cặp giá trị là NDCG@10 và Recall@100. Riêng `overlap` là tỷ lệ trùng Top 10 và Top 100.

Chạy `python -m scripts.trace_emotion` với lịch sử Git cục bộ và Ollama có BGE-M3 để kiểm chứng mẫu. Các tệp phân tích chỉ lưu mã bài và số liệu, không sao chép lời bài hát hay mô tả cũ. Hai script chỉ ghi vào thư mục báo cáo này.

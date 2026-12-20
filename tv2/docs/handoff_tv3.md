# Bàn giao TV2 cho TV3

TV2 nhận danh sách mã bài và trả danh sách xếp hạng M6. TV3 xử lý hội thoại, tìm mã bài, tra thông tin hiển thị và giải thích gợi ý. TV2 không nhận văn bản tự do.

## 1. Kiểm tra sau khi nhận nhánh

Chạy trong thư mục gốc dự án với Python 3.11 trở lên. Nếu môi trường đã có thư viện thì bỏ qua lệnh cài.

~~~powershell
python -m pip install -r requirements.txt
python -B scripts/validate.py
python -B -m tv2.verify
python -B -m tv2.recommender
~~~

Hai bước kiểm tra đối chiếu dữ liệu V6 và hồ sơ đã khóa. Lệnh cuối lấy ba mã đầu trong `data/processed/demo_90_10.json` rồi in năm gợi ý. Danh sách demo dùng để chọn đầu vào. Tầng tìm ứng viên vẫn dùng danh mục Full. TV3 cần phân biệt tỷ lệ 90/10 của demo với phân phối của kết quả.

## 2. Tích hợp

~~~python
from tv2.recommender import MusicRecommender

# Khởi tạo một lần khi dịch vụ khởi động. Giữ lại đối tượng cho các lượt sau.
model = MusicRecommender()

def suggest(seed_ids):
    rows = model.recommend(seed_ids, top_k=10)
    for row in rows:
        track = model.tracks[model.lookup[row["track_id"]]]
        row["title"] = track["title"]
        row["artist"] = track["artist_normalized"] or track["artist"] or "Chưa rõ nghệ sĩ"
        row["zing_url"] = (track["page_url"] or None) if track["url_basis"] == "zing" else None
    return rows

print(suggest(["ZZ909ZEI", "Z69FIDW9", "Z6708WAZ"]))
~~~

- Mỗi kết quả gốc gồm `track_id` chuẩn, `rank` từ 1 và `score` là điểm chọn của MMR. Điểm có thể âm, không phải xác suất. Giữ thứ tự theo `rank`.
- Đầu vào là list hoặc tuple mã phân biệt hoa thường. Bộ đọc nhận cả bí danh có trong ánh xạ V6, loại mã trùng sau quy đổi và loại bài đầu vào khỏi kết quả. Đánh giá chính thức sử dụng đúng 3 bài.
- Danh sách rỗng trả về `[]`. Khi thiếu bài, giao diện nên mời người dùng chọn bài. Sai dạng danh sách gây `TypeError`. Mã lạ hoặc `top_k` ngoài các số nguyên từ 1 đến 100 gây `ValueError`. Yêu cầu người dùng xác nhận lại bài khi không tìm được mã.
- Ẩn nút nghe nếu `zing_url` trống. Có thể giải thích chung rằng hệ thống kết hợp độ giống nội dung và các bài thường xuất hiện cùng nhau trong playlist. Tránh khẳng định một lý do cụ thể cho từng bài nếu không có bằng chứng.
- TV2 khởi tạo Item-KNN và ALS từ Warm Train, nạp trọng số M4 đã khóa và chuẩn bị đặc trưng. Khởi tạo có thể mất vài giây. Thời gian trong bảng Test chỉ đo từng truy vấn sau khởi tạo.
- Không cần thư mục `exports/`, không cần chạy lại các thí nghiệm. Nếu dữ liệu V6 thay đổi, đối chiếu với TV1 trước khi dùng lại trọng số. Không xóa hồ sơ Test để chạy lại.

## 3. Kiểm tra tích hợp

Dùng cùng ba seed hai lần và kiểm tra mã bài, thứ hạng không đổi. Kiểm tra kết quả không trùng seed, không lặp mã, không quá giới hạn và URL hiển thị đúng nguồn. Nếu TV3 xếp hạng lại, giữ riêng thứ tự TV2 để có thể đối chiếu. Điểm trong [bảng Test](../results/test/TEST.md) chỉ áp dụng cho đầu ra TV2.

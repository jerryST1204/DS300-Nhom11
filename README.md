## Dữ liệu TV1 V4

Dữ liệu ZingMP3, mã đọc, báo cáo và kiểm tra nằm trong [tv1_data_v4](tv1_data_v4/README.md). Xem [kết quả](tv1_data_v4/reports/EDA.md).

# Music Recommendation Data Pipeline

Các script này thu thập thông tin playlist Spotify, tìm lời bài hát trên Zing MP3 và trích xuất đặc trưng âm thanh để phục vụ dự án gợi ý nhạc.

## Các tệp

- `run.py`: tìm playlist V-Pop bằng Spotify API, dùng Playwright thu thập thông tin playlist và track; lưu CSV trong thư mục `data/`.
- `crawl.py`: các hàm đọc nội dung playlist Spotify được `run.py` sử dụng.
- `mp3.py`: ghép track Spotify với bài hát trên Zing MP3 và lấy lời bài hát; mặc định lưu `dataMP/zingmp3_lyrics.csv`.
- `clean.py`: loại các bản ghi không có lời từ CSV và JSONL trong `dataMP/`, tạo các tệp hậu tố `_clean`.
- `test.py`: tải audio Zing MP3 và tính tempo, chroma, MFCC, spectral centroid và zero-crossing rate; lưu kết quả vào `SongFeatures.csv`.

## Yêu cầu

- Python 3.10 trở lên.
- Có kết nối Internet và quyền truy cập Spotify API, Zing MP3 API.
- Cài các thư viện Python cần thiết:

  ```bash
  python -m pip install pandas spotipy playwright beautifulsoup4 zingmp3-api librosa numpy requests audioread
  python -m playwright install chromium
  ```

`librosa` cần các dependency âm thanh phù hợp với hệ điều hành. `test.py` tải audio và có thể cần nhiều dung lượng ổ đĩa.

## Cấu hình Spotify

Tạo tệp `.env` cạnh `run.py` và khai báo thông tin ứng dụng Spotify:

```dotenv
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
```

Không đưa `.env` hoặc thông tin xác thực lên GitHub.

## Chạy pipeline

Chạy các lệnh từ thư mục chứa các script:

1. Tìm playlist và thu thập track:

   ```bash
   python run.py
   ```

   Kết quả được lưu tại `data/spotify_test_2_playlist_metadata.csv` và `data/spotify_test_2_playlist_tracks.csv`. Script có thể xử lý tối đa 1.000 playlist theo cấu hình trong mã.

2. Tìm lời bài hát. Truyền CSV vừa tạo làm đầu vào vì đường dẫn mặc định của `mp3.py` là `musicrecommend/data/spotify_test_2_playlist_tracks.csv`:

   ```bash
   python mp3.py --input data/spotify_test_2_playlist_tracks.csv --limit 10
   ```

   Bỏ `--limit 10` để xử lý tất cả track còn lại. Có thể đặt `--output` để đổi tệp CSV đầu ra.

3. Làm sạch dữ liệu lời bài hát:

   ```bash
   python clean.py --data-dir dataMP
   ```

   Thư mục cần có `zingmp3_lyrics.csv` và `zingmp3_lyrics.jsonl`; kết quả là `zingmp3_lyrics_clean.csv` và `zingmp3_lyrics_clean.jsonl`.

4. Tải audio và trích xuất đặc trưng:

   ```bash
   python test.py --limit 10
   ```

   Bỏ `--limit 10` để xử lý toàn bộ bài hát đang chờ. Audio được lưu trong `audio/`; chương trình có thể tiếp tục từ kết quả đã hoàn thành khi chạy lại. Có thể đặt `--min-free-gb 0` để tắt ngưỡng dung lượng trống tối thiểu.

Các bước thu thập phụ thuộc vào dịch vụ bên ngoài và giới hạn truy cập của chúng. Nên chạy với giới hạn nhỏ trước; chỉ xử lý dữ liệu mà bạn có quyền sử dụng.

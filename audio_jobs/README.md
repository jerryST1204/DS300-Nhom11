# Phân công Audio Features

Ba danh sách CSV chỉ gồm bài Zing chưa có audio trong bản dữ liệu hiện tại.
Giữ nguyên các danh sách khi chia sẻ. Mỗi bài thuộc đúng một người.
Đây là mã trích xuất từ bản ghi âm được phép sử dụng, cần đặt file theo
`track_id` như `Z1234567.mp3` trong thư mục audio. Các URL trong CSV hỗ trợ
đối chiếu bài hát. Công cụ chưa tự tải nhạc từ ZingMP3.

Mỗi người cài thư viện ở thư mục gốc dự án, ví dụ trên PowerShell

```powershell
python -m pip install -r audio_jobs/requirements.txt
```

Chạy cho Huấn, đổi tên thành `phu` hoặc `local` cho người tương ứng

```powershell
python -m audio_jobs.extract --manifest audio_jobs/huan.csv --audio-dir D:\audio --output .work/audio_results/huan
```

Có thể chạy lại cùng lệnh để bỏ qua bài đã thành công. Bài thiếu file hoặc lỗi
được ghi vào SQLite và thử lại ở lần chạy sau. Dùng bản ghi đúng phiên bản bài
hát, tối thiểu 5 giây. Trích xuất tối đa 30 giây đầu ở 22.050 Hz.
Trình đọc MP3/M4A có thể cần FFmpeg tùy máy. Dùng cùng phiên bản thư viện và
cùng quy trình chọn đoạn cho cả ba người.

Gửi thư mục kết quả của mỗi người về máy tổng hợp, đặt tại
`.work/audio_results/local`, `huan`, `phu`. Chỉ sao chép SQLite sau khi
dừng chương trình. Tạo CSV kiểm tra riêng

```powershell
python -m audio_jobs.merge --results .work/audio_results --output .work/audio_results/new_features.csv
```

CSV này chứa đặc trưng thô mới, chưa thay đổi dữ liệu chính. Trước khi tích
hợp cần đối chiếu bản thu và cách trích xuất với bộ cũ, kiểm tra trên cùng
bài nếu có, rồi chuẩn hóa bằng Train. Bộ cũ chưa rõ toàn bộ tham số trích xuất.
Không đưa file âm thanh hoặc checkpoint vào Git. Chỉ chia sẻ bản ghi có quyền
sử dụng. Mood 8 nhãn cần nguồn nhãn và đánh giá riêng.

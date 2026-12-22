# Thu Audio Features ZingMP3

Nhánh này chỉ chứa code và danh sách được giao. Mỗi bài được trích 28 đặc trưng
tempo, chroma, MFCC, spectral centroid và zero crossing rate từ tối đa 30 giây
đầu của luồng công khai có thể truy cập. Khả năng lấy được phụ thuộc nguồn.

## Chạy

Cài Python 3.11 hoặc 3.12, mở PowerShell tại thư mục clone rồi chạy

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -B collect.py --hours 8
```

Có thể Ctrl+C và chạy lại cùng lệnh. Chương trình bỏ qua ID đã ghi trong
`results/progress.sqlite`, kể cả trạng thái lỗi. Xem số lượng từng trạng thái
in khi dừng. Đặt `--hours 2` để giới hạn một phiên. Cần Internet và quyền truy
cập nguồn. Khi nguồn từ chối truy cập chương trình dừng. Không chạy hai phiên
trên cùng thư mục kết quả. Chỉ sử dụng luồng mà bạn được phép xử lý.

## Bàn giao

Dừng chương trình rồi gửi riêng `results/progress.sqlite` cho người tổng hợp.
Tệp chứa ID, trạng thái và vector số, không chứa file âm thanh. Không commit
thư mục results hoặc môi trường .venv. Người tổng hợp kiểm tra danh sách và
thống nhất cách chuẩn hóa trước khi tích hợp vào dữ liệu chính.

Nguồn có thể yêu cầu tài khoản hoặc giới hạn truy cập. Không tìm cách vượt
giới hạn. Kết quả có thể khác bộ đặc trưng cũ do cách chọn đoạn và phiên bản
thư viện.

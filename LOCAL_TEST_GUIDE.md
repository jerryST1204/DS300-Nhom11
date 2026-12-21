# DS300 Music Recommendation Lab

## Cấu hình hiện tại

Chat mặc định dùng M7. Bật Hybrid TV3 để thử RRF nhiều kênh và BGE-M3 để bổ sung tìm kiếm ngữ nghĩa. BGE-M3 cần Ollama local và có thể chậm ở lần đầu. Bật Qwen để thử xếp hạng cho câu có sở thích mềm. Khi thiếu Ollama hoặc phản hồi lỗi, hệ thống dùng thứ tự dự phòng.

Tab so sánh hỗ trợ M0–M10 và hybrid. M8–M10 dùng Ollama local, có giới hạn 20 ứng viên. Xem trường dự phòng khi so sánh. Trong Debug, mở từng mục để xem nguồn ứng viên, điểm, bộ lọc và phản hồi mô hình. Các thử nghiệm trên playlist là tín hiệu gián tiếp, xem [ghi chú nghiên cứu](tv3/results/RESEARCH_NOTES.md).

## Chạy trên Windows

Mở thư mục gốc dự án và chạy `run_test_web.bat`. Hoặc chạy trong PowerShell

```powershell
python -X utf8 -B -m tv3.lab
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765). Nếu cổng đang dùng, chạy `python -X utf8 -B -m tv3.lab --port 8766` rồi mở địa chỉ tương ứng. Nhấn Ctrl+C để dừng. Dùng môi trường Python đã cài thư viện trong `tv2/requirements-tested.txt`.

## Thử nghiệm

1. **AI Chat** nhập “Bước Qua Nhau của Vũ.”, sau đó “Chỉ 3 bài nhạc Việt không remix”. Chọn bài khi được hỏi. Bật Qwen nếu Ollama đang chạy.
2. **Tìm nhạc** tìm tên hoặc nghệ sĩ, lọc ngôn ngữ, thể loại, năm. BGE-M3 cần model `bge-m3:latest` trên Ollama. Chọn bài làm mẫu.
3. **So sánh model** chọn mã mẫu và các model, sau đó chọn Top K.
4. **Playlist & cá nhân hóa** nhập mã mẫu hoặc dùng bài đã chọn, tạo playlist và chỉnh sửa.
5. **Debug** xem trạng thái và dấu vết lượt chat gần nhất.
6. **Đánh giá** xem các kết quả đã lưu cùng nguồn dữ liệu.
7. **Hệ thống** kiểm tra trạng thái model và Ollama. Có thể dùng chat với Qwen tắt.

Phiên được lưu trong RAM của máy chủ và tách theo tab trình duyệt. Khởi động lại máy chủ sẽ xóa phiên. Playlist Zing thể hiện đồng xuất hiện, chưa phải lịch sử nghe cá nhân. Link bài hát mở trang Zing khi có URL hợp lệ. Không cần tài khoản hoặc dịch vụ đám mây.

## Kiểm thử

```powershell
python -X utf8 -B -m unittest discover -s tv3/tests
```


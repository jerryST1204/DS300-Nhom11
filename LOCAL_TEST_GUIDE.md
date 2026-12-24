# Hướng dẫn chạy thử

Từ thư mục gốc, chạy `run_test_web.bat` hoặc dùng PowerShell.

```powershell
python -X utf8 -B -m assistant.lab
```

Mở [Web Local](http://127.0.0.1:8765). Nếu cổng đang dùng, thêm `--port 8766` và mở cổng tương ứng. Nhấn Ctrl+C để dừng.

Trong AI Chat, thử “Bước Qua Nhau của Vũ.” rồi “Chỉ 3 bài nhạc Việt không remix”. Có thể chọn bài khi hệ thống hỏi lại. Tab Debug hiển thị trạng thái phiên và bằng chứng xếp hạng. Phiên được lưu trong bộ nhớ máy chủ.

Luồng mặc định không cần Ollama. Các thử nghiệm dùng mô hình cục bộ cần cài Ollama và đúng model tương ứng. Xem [kết quả đánh giá](assistant/results/FINAL_AUDIT.md) để biết phạm vi kiểm thử.

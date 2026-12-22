# Thu Lyrics ZingMP3 · Huấn

Nhánh này chỉ chứa bộ thu Lyrics được giao cho Huấn. `queue.csv` có 6893 URL. Số bài lấy được lời phụ thuộc nguồn. Công cụ lưu vector BGE-M3 và trạng thái, không lưu lời thô.

## Chạy

Mở PowerShell tại thư mục clone. Cài Python 3.11+ và Ollama, sau đó chạy

```powershell
python -m pip install -r requirements.txt
ollama pull bge-m3:latest
python -X utf8 -B collect.py --hours 8
```

Ollama cần chạy tại 127.0.0.1:11434 với đúng phiên bản model trong `worker.json`. Có thể Ctrl+C rồi chạy lại. `results.sqlite` được cập nhật từng bài và tự bỏ qua ID đã xử lý. Nếu nguồn yêu cầu dừng, đợi trước khi tiếp tục. Không chạy hai tiến trình trên cùng thư mục.

## Bàn giao

Dừng chương trình rồi gửi riêng `results.sqlite` cho người tổng hợp. Không đưa tệp này lên Git. Người tổng hợp dùng `scripts.lyrics_results merge huan <đường-dẫn-results.sqlite>` trong dự án chính. Không sửa `queue.csv` hoặc `worker.json`.

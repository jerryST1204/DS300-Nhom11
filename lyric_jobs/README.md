# Thu thập Lyrics

Ba phần đã được cố định trong `assignments.json`. Mỗi mã bài chỉ thuộc một người. Các URL đã thử trước khi chia được giữ nguyên trong checkpoint của máy ban đầu. Số lượng là URL cần thử, số bài lấy được lời có thể thấp hơn.

## Chạy

Huấn dùng nhánh `lyric-huan`, Phú dùng nhánh `lyric-phu`. Nhánh đặt sẵn người chạy trong `worker.json`. Máy cần Python, thư viện trong `requirements.txt`, Ollama và `bge-m3:latest` đúng digest trong `data/manifest.json`.

```powershell
python -m pip install -r requirements.txt
ollama pull bge-m3:latest
python -X utf8 -B -m scripts.lyrics_jobs --counts
python -X utf8 -B -m scripts.lyrics_jobs --hours 8
```

Bạn có thể dừng bằng Ctrl+C và chạy lại cùng lệnh. Checkpoint và log ở `.work/lyrics_overnight/`. Nguồn có thể thiếu lời hoặc từ chối truy cập. Công cụ bỏ qua chuyển hướng và dừng khi nguồn yêu cầu ngừng truy cập.

## Gửi kết quả

Mỗi người xuất kết quả vào thư mục cục bộ, rồi gửi tệp SQLite riêng cho người tổng hợp qua kênh riêng. Không commit tệp này hoặc checkpoint lên Git.

```powershell
New-Item -ItemType Directory -Force lyrics_results
python -X utf8 -B -m scripts.lyrics_results export huan lyrics_results/huan.sqlite
```

Phú thay `huan` bằng `phu`. Người tổng hợp dừng tiến trình thu trước khi nhập, sao lưu checkpoint, rồi chạy

```powershell
python -X utf8 -B -m scripts.lyrics_results merge huan lyrics_results/huan.sqlite
python -X utf8 -B -m scripts.lyrics_results merge phu lyrics_results/phu.sqlite
```

Kết quả gộp vẫn ở checkpoint cục bộ. Các vector chưa tự động được đưa vào dữ liệu phục vụ. Giữ nguyên `assignments.json` trên cả ba máy.

# DS300 · Hệ khuyến nghị âm nhạc

Dự án khuyến nghị nhạc Việt theo hội thoại tiếng Việt, sử dụng danh mục ZingMP3. Danh sách phát cung cấp tín hiệu đồng xuất hiện bài hát. Dữ liệu chưa có lịch sử nghe cá nhân.

Luồng mặc định **VieMuse 28k (Missing-Modality)** sử dụng toàn bộ **28.665 bài** ZingMP3 (`22.267` bài có Audio Features, `14.594` bài có Lyrics Embedding, 100% có Song Text và Summary). **Content Cosine** dùng Song Text `50%` + Summary `50%` (`Lyrics = 0`, `Audio = 0`). **Two-Tower** dùng trọng số Song Text `80%`, Audio `10%`, Lyrics `10%` theo cơ chế *zero-masking* kèm 2 cờ nhị phân độ phủ (`flag_scale = 0,1`, seed `42`, 5 epochs). **Item-KNN** (`k = 200`) và **Implicit ALS** (`factors = 64, alpha = 40`) dùng tương tác playlist đã lọc. **RRF** (`equal`, `k = 10`) và **MMR** (`λ = 0,90`) kết hợp và xếp lại kết quả.

Cấu hình chạy nằm tại [serving.json](reports/full_28k/serving.json). Kết quả đánh giá cuối cùng đã khóa (Validation 341, Test 158, Test lọc Jaccard ≥ 0,8 [147], Fresh ZingMP3 đóng băng 205) nằm tại [final_locked_evaluation.json](reports/full_28k/final_locked_evaluation.json). Kết quả các vòng quét tham số nằm tại [full_hyperparam_sweep.json](reports/full_28k/full_hyperparam_sweep.json) và kiểm toán Jaccard tại [jaccard_audit.json](reports/full_28k/jaccard_audit.json). Kết quả bản 12k cũ vẫn được giữ tại `reports/experiment_12k/` và `reports/final_12k/` để tham khảo đối chứng.

## Chạy thử

Tại thư mục gốc, dùng Python 3.12 và cài thư viện.

```powershell
python -m pip install -r requirements.txt
python -X utf8 -B -m assistant.lab --open
```

Mở [Web Local](http://127.0.0.1:8765). Trên Windows có thể chạy `run_test_web.bat`. Nhấn Ctrl+C để dừng. Luồng mặc định hoạt động không cần Ollama.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `data/` | Danh mục, playlist, đặc trưng và tập chia |
| `source/` | Bản chụp nguồn và thông tin xuất xứ |
| `scripts/` | Thu thập, xử lý, kiểm tra và phân tích dữ liệu |
| `recommendation/` | Mô hình tìm và xếp hạng ứng viên, đánh giá và kết quả |
| `assistant/` | Hiểu câu tiếng Việt, quản lý phiên, lọc và Web Local |
| `experiments/dialogue/` | Thực nghiệm và đánh giá hội thoại |
| `reports/` | Báo cáo ACL, hình và tài liệu đánh giá |
| `.work/` | Checkpoint và tệp làm việc cục bộ, không đưa lên Git |

## Kiểm tra

```powershell
python -X utf8 -B -m scripts.validate_zing_only
python -X utf8 -B -m unittest discover -s recommendation/tests -p 'test_*.py'
python -X utf8 -B -m unittest discover -s assistant/tests -p 'test_*.py'
```

Xem [hướng dẫn thử](LOCAL_TEST_GUIDE.md), [kế hoạch](PROJECT_PLAN.md), [bàn giao](HANDOFF.md) và [báo cáo](reports/paper/main.tex). Kết quả xếp hạng của cấu hình hiện tại nằm trong `reports/current_evaluation/`. `reports/zing_only/` chứa checkpoint và kết quả ở giai đoạn trước mở rộng Lyrics. Luồng mặc định dùng quy tắc tiếng Việt, không cần LLM.

Để đánh giá lại cấu hình hiện tại, chọn đường dẫn đầu ra chưa tồn tại.

```powershell
python -X utf8 -B -m scripts.evaluate_current reports/evaluation_run
```

Danh mục gốc có 28.665 bài ZingMP3, trong đó 22.267 bài có Audio Features và 14.594 bài có Lyrics Embedding. Luồng phục vụ mặc định VieMuse sử dụng tập con 12.728 bài có đầy đủ cả Audio Features và Lyrics Embedding.

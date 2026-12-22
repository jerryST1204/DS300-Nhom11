# Bàn giao hệ khuyến nghị âm nhạc

## Luồng chính

1. Hiểu yêu cầu tiếng Việt bằng quy tắc và lưu trạng thái phiên.
2. Truy xuất ứng viên bằng Item-KNN, Implicit ALS, Content Cosine và Two-Tower. Kết hợp bằng Reciprocal Rank Fusion và Maximal Marginal Relevance.
3. Lọc điều kiện, loại bài đã hiển thị, ưu tiên sở thích và trả kết quả về Web.

Không cần Ollama hoặc LLM để chạy luồng chính. Các thử nghiệm cũ được lưu trong `music_conversation/results/` và các mô-đun nghiên cứu đi kèm.

## Chạy và kiểm tra

```powershell
python -m pip install -r music_recommendation/requirements-tested.txt
python -X utf8 -B -m music_conversation.lab --open
```

Chạy từ thư mục gốc. Có thể dùng `run_test_web.bat` sau khi cài thư viện.

```powershell
python -X utf8 -B scripts/validate.py
python -X utf8 -B -m music_recommendation.verify
python -X utf8 -B -m unittest discover -s music_recommendation/tests
python -X utf8 -B -m unittest discover -s music_conversation/tests
```

## Dữ liệu và giới hạn

Dữ liệu, vector và tập chia nằm trong `data/`. Kết quả và checkpoint đã khóa nằm trong `music_recommendation/results/`. Playlist phản ánh sự đồng xuất hiện bài hát. Phản hồi cá nhân trong Web chỉ lưu trong RAM của phiên. Nhãn cảm xúc có độ phủ hạn chế.

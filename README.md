# DS300 — Hệ khuyến nghị âm nhạc tiếng Việt

Hệ thống dùng dữ liệu ZingMP3 để tìm bài, gợi ý theo bài mẫu hoặc yêu cầu tiếng Việt, và tạo playlist trong phiên.

## Kiến trúc

| Tầng | Chức năng | Mã nguồn |
|---|---|---|
| 1. Hiểu yêu cầu | Phân tích câu tiếng Việt bằng quy tắc, nhận diện bài mẫu và lưu trạng thái hội thoại | `music_conversation/nlu.py`, `seeds.py`, `conversation.py` |
| 2. Khuyến nghị | Kết hợp Item-KNN, Implicit ALS, Content Cosine và Two-Tower bằng Reciprocal Rank Fusion; cân bằng độ đa dạng bằng Maximal Marginal Relevance | `music_recommendation/` |
| 3. Hoàn thiện kết quả | Lọc điều kiện, loại bài đã hiển thị, ưu tiên sở thích, giải thích và trả kết quả | `music_conversation/catalog_retrieval.py`, `engine.py` |

Web và API cục bộ nằm trong `music_conversation/lab.py` và `lab.html`. Luồng chính không gọi LLM hoặc dịch vụ suy luận bên ngoài. Các thử nghiệm cũ được giữ để đối chiếu trong `experimental_engine.py`, các mô-đun nghiên cứu và `music_conversation/results/`.

## Chạy trên Windows

Dùng Python 3.11 trở lên tại thư mục gốc.

~~~powershell
python -m pip install -r music_recommendation/requirements-tested.txt
python -X utf8 -B -m music_conversation.lab --open
~~~

Hoặc chạy `run_test_web.bat` sau khi cài thư viện. Mở http://127.0.0.1:8765. Dùng Ctrl+C để dừng.

## Kiểm tra

~~~powershell
python -X utf8 -B scripts/validate.py
python -X utf8 -B -m music_recommendation.verify
python -X utf8 -B -m unittest discover -s music_recommendation/tests
python -X utf8 -B -m unittest discover -s music_conversation/tests
~~~

## Dữ liệu và giới hạn

- `data/processed/` chứa danh mục, playlist và ánh xạ mã bài.
- `data/embeddings/` chứa vector cùng mặt nạ độ phủ. `data/splits/` chứa các tập chia.
- Playlist thể hiện quan hệ đồng xuất hiện. Hồ sơ người nghe trong Web chỉ được lưu trong RAM của phiên.
- Nhãn cảm xúc còn độ phủ hạn chế. Cảm xúc được dùng như sở thích mềm khi có nhãn.
- Kết quả thực nghiệm đã khóa nằm trong `music_recommendation/results/`. Các mã phương pháp trong hồ sơ cũ được giữ để đối chiếu với cấu hình và số liệu gốc.

Xem [hướng dẫn Web](LOCAL_TEST_GUIDE.md) và [kết quả kiểm tra](music_recommendation/results/test/TEST.md).

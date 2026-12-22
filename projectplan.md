# Kế hoạch triển khai hệ khuyến nghị

## Kiến trúc

| Tầng | Chức năng | Mã nguồn |
|---|---|---|
| Hiểu yêu cầu | Phân tích tiếng Việt bằng quy tắc, lưu ngữ cảnh | `music_conversation/nlu.py`, `conversation.py`, `seeds.py` |
| Khuyến nghị | Truy xuất bằng các phương pháp cộng tác và nội dung, kết hợp và cân bằng đa dạng | `music_recommendation/models/`, `recommender.py` |
| Hoàn thiện | Lọc điều kiện, loại trùng, ưu tiên sở thích, giải thích | `music_conversation/catalog_retrieval.py`, `engine.py` |

## Công việc còn lại

- Kiểm tra dữ liệu và hồ sơ thực nghiệm bằng các lệnh trong [HANDOFF.md](HANDOFF.md).
- Đối chiếu số liệu báo cáo với `music_recommendation/results/test/full_test.json`.
- Kiểm tra Web và chuẩn bị ví dụ hội thoại cho buổi bảo vệ.
- Hoàn thiện báo cáo ACL tiếng Việt và slide theo yêu cầu học phần.

Luồng chính không dùng LLM. Giữ nguyên tập chia và hồ sơ Test đã khóa khi trình bày số liệu.

# Danh mục Lyrics sau khi gộp

Ngày 22/12/2026, bản Zing-only V7 có 14.594 vector Lyrics trên 28.665 bài
(50,91%). Mỗi vector BGE-M3 có 1.024 chiều, chuẩn hóa L2.

| Nguồn | Số vector |
|---|---:|
| Danh mục trước khi gộp | 3.186 |
| Checkpoint local, gồm các lượt đã thu trên máy | 7.782 |
| Kết quả Phú bổ sung sau khi loại ID trùng | 3.626 |
| Tổng | 14.594 |

Khi hai lượt thu cùng ID, giữ vector trong checkpoint local. Các trạng thái
không có lời và chuyển hướng được giữ trong bản SQLite gộp ở thư mục
`.work/lyrics_merge/` để kiểm tra sau này. Chưa nhận tệp kết quả riêng của
Huấn. Lời gốc không nằm trong các vector.

Các tệp phục vụ là `data/embeddings/lyrics.npy` và
`data/embeddings/lyrics_track_ids.json`. Manifest và cấu hình Zing-only đã
được cập nhật hash. Mô hình và trọng số Lyrics 10% được giữ nguyên. Các số
liệu đánh giá trước đây thuộc phiên bản dữ liệu trước khi gộp và cần được
đánh giá lại trước khi trích dẫn cho phiên bản này.

Lệnh kiểm tra `python -B -X utf8 -m scripts.validate_zing_only`. Bản sao
trước khi gộp và SQLite gộp nằm trong
`.work/lyrics_merge/20261222_220318_688107/`.

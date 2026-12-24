# Kịch bản Seminar và tiến độ

Giữ khoảng 16 phút trình bày và 4 phút hỏi đáp. Slide `Seminar_TienDo.pptx` dùng kết quả VieMuse 12k.

| Slide | Nội dung |
|---|---|
| 1–3 | Giới thiệu nhóm, bài toán và mục tiêu |
| 4–7 | Nghiên cứu liên quan và phương pháp kế thừa |
| 8–9 | Danh mục ZingMP3 và quy trình dữ liệu |
| 10–11 | Kiến trúc và các phương pháp |
| 12 | NDCG và Recall trên 53 truy vấn đủ điều kiện |
| 13–15 | Hội thoại, demo và giới hạn |

## Demo

Chọn một bài mẫu trong danh mục. Yêu cầu 5 bài nhạc Việt, tránh rap. Sau đó yêu cầu thêm 5 bài chưa xuất hiện. Giải thích điều kiện bắt buộc và trường hợp không đủ bài phù hợp.

## Câu hỏi ôn tập

- Playlist biểu thị quan hệ đồng xuất hiện và chưa cung cấp lịch sử nghe cá nhân.
- RRF kết hợp thứ hạng từ các nguồn có thang điểm khác nhau.
- Two-Tower học từ các cặp bài cùng playlist và đặc trưng nội dung.
- Test nội bộ đã được khảo sát. Có thể xem thêm tập Zing mới trong `reports/final_12k/fresh/`.
- VieMuse tăng NDCG nhưng giảm Recall so với V7 trên cùng danh mục. Kết quả chấm Mood không thay thế điểm phù hợp theo truy vấn.

## Kết quả cần nhấn mạnh

Trên 53 truy vấn Test nội bộ, VieMuse đạt NDCG@10 0,4536 và Recall@100 63,23%. Trên 160 playlist ZingMP3 mới đủ điều kiện, hai số là 0,4250 và 67,71%. So với V7 cùng danh mục, NDCG tăng và Recall giảm ở cả hai tập. Tập mới cùng nền tảng và chưa có điểm phù hợp từ người nghe.

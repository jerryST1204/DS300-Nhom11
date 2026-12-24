# Kiểm tra trước khi thu qua đêm

Trạng thái tại thời điểm kiểm tra ngày 21/12/2026 theo đồng hồ máy. Chưa chạy lần thực nghiệm.

- Ryzen 5 6600HS, CPU 12% sau kiểm tra. RAM Windows dùng được 13,69 GiB, còn 2,27 GiB. D còn 57,90 GiB. C còn 2,40 GiB. Không chạy đồng thời huấn luyện hoặc LLM nặng.
- Máy dùng nguồn ngoài. Windows đặt ngủ sau 5 phút khi cắm điện, 3 phút khi dùng pin. scripts.lyrics_overnight yêu cầu Windows giữ máy thức trong thời gian thu và trả trạng thái khi thoát. Không chặn gập nắp, ngủ thủ công, mất điện hay khởi động lại.
- Ollama cục bộ trả vector BGE-M3 1.024 chiều hợp lệ, phiên bản khớp manifest. robots.txt cho phép các URL trong hàng đợi khi kiểm tra. Pipeline đọc lại định kỳ và dừng khi bị từ chối.
- Đã kiểm tra 100 dòng SQLite gồm 88 vector hợp lệ và 12 bài thiếu lời. Thử ngắt trên bản sao trước lượt 101, tiếp tục với phản hồi mô phỏng cho đúng lượt này. Không tải thêm bài thật. Chạy lại không trùng.
- 75/75 kiểm thử hội thoại liên quan đạt qua 9 nhóm. khuyến nghị đạt 43/45. test_cache_rejection và test_evidence dừng ở bước đối chiếu manifest V6 với V7. Giữ nguyên khóa V6. Kiểm tra V7 riêng đạt cả trên bản đang dùng và bản sao, 28.665 ID và 499 truy vấn. Mô hình sao lưu trả 10 bài khác nhau với mẫu Z860A6I9.
- Bản sao cục bộ .work/dataset_snapshot/baseline_20261221_222507 gồm 263 tệp, 298.426.685 byte, có SHA-256 trong snapshot.json. Có data, trọng số và cấu hình, mã Python, CSV/JSON kiểm thử chính, kết quả thực nghiệm và bản sao SQLite. Không bao gồm môi trường Python, trọng số Ollama hay toàn bộ kho Git. Cùng ổ D nên không bảo vệ trước lỗi ổ đĩa.
- Mốc đối chiếu RRF + MMR với Lyrics 10% trên Test nội bộ đã xem trước có NDCG@10 0,35973 và Recall@100 59,46%. lần thực nghiệm có 48/50 câu trả kết quả mỗi phương pháp. Chưa có điểm người nghe.
- Lệnh dự kiến cho lần thực nghiệm từ thư mục music-recommendation là python -m scripts.lyrics_overnight --limit 22505 --total 12000 --hours 8. Không ghi đè dữ liệu chính. Theo dõi .work/lyrics_overnight/run.log. Mỗi lần khởi động lại tính lại thời lượng.

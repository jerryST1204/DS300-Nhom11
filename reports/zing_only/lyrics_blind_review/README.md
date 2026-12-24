# Chuẩn bị thu thêm vector lời bài hát ZingMP3

Chạy từ thư mục music-recommendation trên máy đã cài Ollama và bge-m3:latest. Chưa thay dữ liệu phục vụ. Tệp pilot.json là kết quả kiểm tra 100 URL đầu, không phải mục tiêu 100 vector thành công.

## Lệnh

- Thử 100 bài hoặc tiếp tục đến đủ 100 bài đã kiểm tra bằng python -m scripts.lyrics_overnight --limit 100
- Kiểm tra SQLite và vector bằng python -m scripts.lyrics_overnight --audit
- Tạo báo cáo bằng python -m scripts.lyrics_pilot_report
- Theo dõi bằng Get-Content .work/lyrics_overnight/run.log -Tail 10 -Wait
- Sau khi hoàn thành lần thực nghiệm, lệnh cho lần thực nghiệm là python -m scripts.lyrics_overnight --limit 22505 --total 12000 --hours 8

Giới hạn số bài kiểm tra và số vector là lũy kế từ checkpoint. Tổng mục tiêu tính cả 3.186 bài có sẵn. Thời gian 8 giờ tính từ mỗi lần khởi chạy, kiểm tra giữa các bài. Chạy lại sau gián đoạn cần đặt số giờ còn lại nếu muốn dừng đúng giờ. Ctrl+C dừng và giữ mọi dòng đã commit. Không dùng script cài đặt của lần mở rộng 1.000 bài để nhập checkpoint này.

## Phạm vi và an toàn dữ liệu

Chỉ dùng URL bài hát ZingMP3 khớp ID và có hỗ trợ Train. Đưa 215 lượt không có lời hợp lệ từ lần trước xuống cuối, trong từng nhóm ưu tiên số playlist Train giảm dần rồi đến ID. Không đọc danh sách đáp án Validation hay Test. Không truy cập nguồn ngoài ZingMP3 và Ollama local.

Kiểm tra robots.txt khi bắt đầu và định kỳ mỗi giờ. Không theo chuyển hướng. Chờ ít nhất một giây giữa các lượt lấy trang và áp dụng giới hạn dài hơn nếu nguồn yêu cầu. Dừng khi nhận 401, 403, 429, quy tắc cấm hoặc 20 lần liên tiếp không thành công. Với lỗi tạm thời, thử lại tối đa hai lần. Không tự khởi động lại khi bị từ chối.

Chỉ nhận lời có ít nhất 40 từ và 15 từ khác nhau theo bộ tách từ đơn giản. Mã hóa tối đa 6.000 ký tự đầu bằng BGE-M3 local. Kiểm tra 1.024 chiều, hữu hạn, chuẩn L2, ID duy nhất và không giao với danh mục Lyrics hiện có. Các kiểm tra này không chứng minh lời khớp chính xác từng bản thu.

Checkpoint ở .work/lyrics_overnight/progress.sqlite lưu ID, trạng thái, số từ, vector float32, số tương tác Train và thời gian. Dữ liệu nằm ngoài Git. Không lưu lời nguyên văn, nên không tăng độ phủ tìm nguyên câu. Không ghi vào data/. Cần kiểm tra và đồng bộ riêng sau khi thu xong. ETA dựa trên tốc độ quan sát, có thể thay đổi theo độ phổ biến bài và điều kiện mạng.

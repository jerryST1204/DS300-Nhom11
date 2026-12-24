# Chấm mức phù hợp của gợi ý

Mở `ratings.csv` bằng UTF-8. Với mỗi dòng, nghe bài và đối chiếu với các bài mẫu trong `seed_titles`. Điền `grade` bằng 0 (không phù hợp), 1 (phù hợp một phần) hoặc 2 (phù hợp rõ). Để trống nếu chưa chấm. Không sửa mã bài hay mã truy vấn.

Thứ tự bài đã được trộn và không hiển thị phương pháp. Không mở `private_key.json` trước khi chấm xong. Với nhiều người chấm, mỗi người dùng một bản sao riêng của CSV và ghi lại người chấm. Đây là tập truy vấn Test từng được xem nên kết quả có tính thăm dò.

Sau khi lưu điểm vào `ratings.csv`, chạy `python -B -X utf8 -m scripts.score_blind_12k` từ thư mục gốc. Điểm chỉ tính cho truy vấn đã chấm đủ và có ít nhất một bài phù hợp. Với nhiều người, chấm từng bản riêng rồi so sánh kết quả.

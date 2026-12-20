# Kết quả TV3 · V6

Bản chạy [live_v1](live_v1.json) dùng mã nguồn 9cc3d05 với M6 mặc định, Qwen2.5:3B và cấu hình ghi trong JSON. Xem [cách chạy](../README.md) và [bộ ca](../tests/cases.csv). Thời gian trong [nhật ký](phase_timing.csv) tính từ đầu mỗi phase tới commit chức năng. Hai cột test_s ghi thời gian riêng của bộ kiểm thử Python. Phase 8 dùng thời lượng kiểm thử TV3 và cột pass ghi số tình huống đạt trước và sau sửa.

## Kiểm tra hành vi

- [Lượt đầu](initial.json) chạy M7, đạt 27/30. Đã sửa nhận diện tên bài có từ chỉ cảm xúc (06), hỏi lại khi người dùng mới chỉ chia sẻ tâm trạng (15) và phủ định nghệ sĩ (22).
- Sau sửa, 30/30 ca đạt trên 44 lượt. Trong đó có 7/7 ca tìm seed, 12/12 ca hỏi lại hoặc xác nhận và 4/4 ca mô phỏng lỗi. Đã dùng các ca này để sửa mã nên đây là kết quả kiểm thử hồi quy. Không dùng tỷ lệ này làm độ chính xác trên người dùng mới.
- Tách 14 lượt điều khiển hoặc hỏi lại và 4 lượt giả lập lỗi khỏi 26 lượt xếp hạng thực tế. Qwen được gọi 24 lần, chấp nhận 23 hoán vị. Ca 20 có một phản hồi trùng ID, được thay bằng thứ tự M7. Tỷ lệ dự phòng trong số lần gọi thật là 4,17%.
- Hai lượt không có ứng viên hợp lệ trong Top 100 sau khi loại bài đã hiện và áp dụng bộ lọc. Ca 17 đổi sang tiếng Anh, ca 25 yêu cầu bài trước năm 2000. Cả hai nhận thông báo thiếu bài. Xử lý đúng yêu cầu phần mềm nhưng không tìm được nhạc.

## So sánh trên cùng 26 lượt

| Kết quả Top 10 | M6 gốc | M7 sau lọc | TV3 bật M8 và có dự phòng |
|---|---:|---:|---:|
| Lượt trả ít nhất một bài và không vi phạm | 17/26 | 24/26 | 24/26 |
| Lượt thỏa trong 7 lượt có bộ lọc bắt buộc | 0/7 | 5/7 | 5/7 |
| Lượt rỗng | 0 | 2 | 2 |
| Số vị trí vi phạm bộ lọc hoặc lịch sử | 82/260 | 0/240 | 0/240 |
| ID ngoài danh sách ứng viên / ID trùng trong một lượt | 0 / 0 | 0 / 0 | 0 / 0 |

M6 vốn không nhận điều kiện hội thoại. M7 tạo ra cải thiện về tuân thủ. M8 chỉ sắp xếp lại trong nhóm đã lọc. Mọi so sánh dùng lịch sử đã ghi của cùng phiên. Các lượt và bài mẫu lặp lại nên không coi là các quan sát độc lập. Trong 240 vị trí TV3 có 112 mã khác nhau. Kiểm tra riêng đối chiếu toàn bộ ID với catalog, lịch sử, bộ lọc và thứ tự dự phòng.

Trên 23 lượt Qwen trả hoán vị hợp lệ, trung bình 7,09 bài của Top 10 M7 còn trong Top 10 M8. ILD@10 tính bằng hàm TV2 trên Emotion lần lượt là 0,25943 (M6), 0,28684 (M7) và 0,29580 (M8). Đây là mô tả khoảng cách vector, chưa đo cảm nhận người nghe.

## Độ trễ

| Phạm vi | Trung vị | P95 |
|---|---:|---:|
| Hiểu câu, M6 và lọc, 26 lượt | 39,69 ms | 53,63 ms |
| Chỉ xếp hạng bằng Qwen, 24 lượt | 9,78 giây | 15,68 giây |
| Toàn lượt có gọi Qwen, 24 lượt | 9,82 giây | 15,72 giây |

Không tính khởi tạo MusicEngine. Có truy vấn lặp, bộ nhớ đệm Ollama và lúc chạy đồng thời kiểm thử khác. Mục tiêu 12 giây chưa đạt ở P95.

## Thử nghiệm riêng về ưu tiên mềm

Trong bộ 30 ca, không có lượt gọi Qwen nào có sở thích mềm. [Kiểm tra bổ sung](year_v1.json) giữ nguyên 20 ứng viên của Z6ZZACB6 và đảo ưu tiên năm công bố trên Zing. Chạy lại bằng `python -X utf8 -B -m tv3.year_probe year_repeat`.

- Ưu tiên sau 2022 có 7 bài phù hợp trong 20 bài. M7 và M8 đều có 3 bài phù hợp trong Top 10.
- Ưu tiên trước 2023 có 13 bài phù hợp. Qwen trả ID lặp nên hệ thống giữ M7 với 7 bài phù hợp.

Chưa có bằng chứng M8 cải thiện mức liên quan. Nên chọn M7 khi ưu tiên độ trễ và duy trì M8 làm cấu hình thực nghiệm. Chưa có người chấm, chưa có đánh giá độc lập ngoài bộ hồi quy. Không áp dụng Recall@100 của TV2 cho kết quả TV3.

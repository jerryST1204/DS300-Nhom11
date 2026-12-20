# V6 · Dữ liệu và phạm vi đánh giá

**Quy ước đánh giá chính.** Nhóm cố định 158 playlist test Full với 474 lượt bài đầu vào và 2.876 lượt đáp án. Chỉ dùng 341 truy vấn validation để chọn tham số. Kết quả test đo khả năng bổ sung bài cho playlist trong danh mục Zing đã chọn. Do cách chọn nguồn ban đầu có sử dụng thống kê tổng hợp, kết quả chưa cho biết hiệu quả trên một nguồn playlist độc lập hay lịch sử nghe cá nhân.

Danh mục có 30.633 bài, gồm 28.665 từ Zing và 1.968 từ Huấn. Nhãn gốc gồm 30.016 vi và 617 en. Tỷ lệ 90/10 chỉ áp dụng cho demo 6.170 bài, gồm 5.553 vi và 617 en theo nhãn gốc.

## Tương tác và chia tập

3.784 playlist biểu thị ngữ cảnh đồng xuất hiện. Không có lịch sử nghe cá nhân hoặc bằng chứng về thứ tự nghe. Mỗi playlist validation và test Full có ba bài đầu vào chọn bằng phép xáo trộn cố định theo mã playlist, các bài còn lại làm đáp án.

| Tập | Playlist train | Bài train | Cặp train | Truy vấn val | Truy vấn test | Lượt đích test |
|---|---:|---:|---:|---:|---:|---:|
| Full | 3.285 | 25.476 | 70.549 | 341 | 158 | 2.876 |
| Warm | 3.225 | 12.377 | 57.450 | 250 | 128 | 2.472 |
| K-core 2 | 3.119 | 12.311 | 57.280 | 249 | 128 | 2.470 |
| K-core 3 | 2.219 | 6.573 | 44.989 | 196 | 116 | 2.167 |
| K-core 5 | 1.384 | 2.862 | 30.724 | 140 | 94 | 1.722 |

Full có 13.099/25.476 bài train chỉ xuất hiện một lần (51,42%), vượt mục tiêu nội bộ 50%. Có 65/2.876 lượt đích test chưa xuất hiện trong train (2,26%). Tỷ lệ này chỉ phản ánh danh mục cố định.

Warm giữ bài có ít nhất hai playlist train. K-core lặp loại bài và playlist train có ít hơn k liên kết tới khi ổn định. Hai cách đều giữ nguyên số cột. Truy vấn sau khi lọc cần còn ít nhất một bài đầu vào và một đáp án. Cold-start bằng 0 trên những tập này do cách lọc. Điểm trên tập con cần đi kèm độ phủ.

## Giới hạn

Đã kiểm tra thêm 1.303 URL sitemap và 712 liên kết chủ đề. Không có truy vấn mới đủ điều kiện từ hai đợt đó. Full dùng holdout nội bộ trên danh mục đã có. Trong 158 playlist test, 155 đã xuất hiện ở bản dữ liệu trước. Nguồn cũ được ưu tiên theo thống kê tổng hợp. Việc tách playlist trong V6 giúp đánh giá nội bộ, chưa chứng minh khả năng tổng quát hóa sang nguồn độc lập.

## Ngôn ngữ và vector

Đợt rà đầu ưu tiên 600 bài ít tương tác có nhãn tạm. Đợt sau lấy 3.000 bài nhãn tạm khác theo thứ tự băm mã. Dấu tiếng Việt và từ tiếng Anh thường gặp hỗ trợ nhãn gốc của 2.184 bài. Có 1.414 bài thiếu bằng chứng và 2 bài có tín hiệu trái nhãn gốc. Cả 1.416 trường hợp được ghi unknown trong bảng rà tự động. Chưa có xác nhận thủ công cho toàn bộ mẫu.

Vector 1.024 chiều gồm emotion cho 30.633 bài, summary cho 2.193 bài và BGE-M3 từ phần lời công khai cho 2.186 bài (7,14%). Lời cần ít nhất 40 từ, dùng tối đa 6.000 ký tự. Chỉ lưu vector và tín hiệu tổng hợp. Xem [số liệu máy đọc được](stats.json).

## Kiểm tra test độc lập ngày 20/12/2026

Đối chiếu 100 sitemap playlist chính thức của Zing với 12.252 mã trong bản chụp trước. Trong 12.262 liên kết hiện tại có 23 mã mới. Đã đọc cả trang web và di động. Sau ánh xạ vào danh mục V6, 21 playlist khớp 0 bài, meChill khớp 1 và HepiHepi khớp 3. Không có playlist đủ 3 bài đầu vào và ít nhất 1 đáp án. Chưa thể đo cold-start hoặc độ đa dạng trên test độc lập. Giữ nguyên 158 truy vấn nội bộ.

Xem [kết quả từng playlist](../source/external/audit.jsonl). Chạy `python -B scripts/external.py` để kiểm tra lại bản chụp. Thêm `--refresh` để kiểm tra mã mới so với bản chụp đã lưu. Kết quả tạm trong `.work/`. Mã được đối chiếu với bản chụp cũ và nguồn đã dùng. Kiểm tra Jaccard trên bài đã ánh xạ với cả ba tập và các playlist mới được giữ, loại từ 0,9. Chỉ dùng các trang công khai. Tập rỗng chưa đủ điều kiện đánh giá.

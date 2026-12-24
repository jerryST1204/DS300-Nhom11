# Bàn giao trước khi chốt Lyrics

## Chạy hệ thống

Từ thư mục gốc, cài thư viện theo `recommendation/requirements-tested.txt`, sau đó chạy `python -X utf8 -B -m assistant.lab`. Mở http://127.0.0.1:8765. Dùng Ctrl+C để dừng web.

## Kiểm tra

```powershell
python -X utf8 -B -m scripts.validate_zing_only
python -X utf8 -B -m unittest discover -s recommendation -p "test_*.py"
python -X utf8 -B -m unittest discover -s assistant/tests -p "test_*.py"
```

Danh mục đang hoạt động là Zing-only V7. Lyrics thu thập nền được lưu riêng trong `.work`. Khi chốt, giữ bản sao dữ liệu và checkpoint, kiểm tra ánh xạ ID và vector trước khi cập nhật manifest. Chọn trọng số trên validation, sau đó chạy lại đánh giá và cập nhật các hình, báo cáo, slide từ cùng phiên bản. Tập test nội bộ đã được xem trước đây.

## Tài liệu

- Báo cáo LaTeX và PDF nằm trong `reports/paper/`.
- Slide Seminar và tiến độ nằm trong `reports/slides/`. Bản hiện tại dùng kết quả V7 trước đợt Lyrics mới.
- Kịch bản và câu hỏi ôn tập nằm trong `reports/slides/KichBan_Seminar.md`.
- Kết quả thực nghiệm nằm trong `reports/zing_only/`.

## Trước khi nộp

Điền tên thành viên, MSSV, giảng viên. Xác nhận yêu cầu độ dài paper Seminar với giảng viên. Kiểm tra số liệu sau khi chốt Lyrics, chạy lại kiểm thử và duyệt PDF. Kiểm tra quyền phân phối dữ liệu trước khi đẩy lên kho công khai. Thay đổi trong Git hiện chưa được đẩy lên remote.

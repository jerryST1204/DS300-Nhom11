# Kết quả chốt VieMuse 12k

Xem [kế hoạch thực nghiệm](../../EXPERIMENT_PLAN.md) để biết phạm vi và cách chạy.

- `audit.json` và `duplicates.json` ghi kiểm tra ID và playlist gần trùng.
- `locked.json` và `fusion.json` ghi cấu hình cùng đối chứng trọng số.
- `fresh/scores_extended.json` ghi điểm từng truy vấn của 160 playlist mới và khoảng bootstrap ghép cặp.
- `fresh/plan.json`, `fresh/extension_plan.json` và các tệp quan sát lưu quy trình lấy mẫu.
- `web.json` ghi kiểm thử hội thoại và thí điểm Mood riêng.
- `listening_study/` chứa phiếu chấm mù. Chưa có điểm người nghe độc lập.

Các playlist mới vẫn thuộc ZingMP3. Kết quả có thiên lệch do lọc danh mục và không đo trực tiếp sự hài lòng của người nghe.


## Mở rộng đánh giá sau khi khóa cấu hình

Kết quả truy vấn bổ sung, Cold-start và 30 kịch bản hội thoại được lưu ở [reports/expanded_12k](../expanded_12k/README.md). Các nhóm cũ và bổ sung được báo cáo riêng. Không dùng truy vấn bổ sung để chọn lại tham số.

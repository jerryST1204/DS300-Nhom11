# Rà soát cuối TV3

## Phạm vi và kết quả

Nhánh `codex/tv3-model`, giữ nguyên V6 và TV2. Các kiểm thử chạy trên Python 3.14 tại máy Windows. Xem `phase_timing_v2.csv` cho thời gian và `bug_registry.csv` cho lỗi đã ghi nhận.

- Bộ kiểm thử Python đạt 50/50 trước sửa hai alias ngôn ngữ cuối. Chạy lại toàn bộ trước khi chốt.
- Benchmark NLU có 150 truy vấn gán nhãn thủ công theo nhóm. Bản khóa dev đạt 70/70, validation 47/50, holdout 25/30. Nhãn holdout được giữ nguyên. Đây là bài kiểm tra phân tích câu, chưa đo mức độ người nghe thích kết quả.
- QA đối kháng ban đầu 76/103 với bộ chấm chặt. Sau sửa bộ chấm theo nhãn từng điều kiện và sửa mã, bản cuối đạt 103/103, 50/50 phiên và 10 phiên độc lập. Xem `regression/qa_final2.json`.
- Web mở bằng Edge, chat hiển thị 10 thẻ, cả 7 tab mở được và không có lỗi JavaScript. Các API search, compare, playlist, next, health và evaluation đã được gọi thực tế.
- Semantic BGE-M3 chạy local lần đầu khoảng 19,51 giây cho truy vấn thử. Tìm trên danh sách tối đa 128 ứng viên chọn bằng metadata. Cache trong RAM, chưa lập chỉ mục toàn danh mục.
- Đo vận hành 30 tình huống, LLM tắt. Bản `evaluation/operational_v2.json` ghi P50 77,43 ms và P95 346,17 ms, không thấy ID sai, trùng, kết quả rỗng hay vi phạm điều kiện được đo. Bản đầu có 8 lượt hỏi chọn bài khi cold-start. Đây là phép đo tổng hợp trên máy thử.

## Kiến trúc

NLU và bộ nhớ phiên tạo điều kiện cứng và sở thích mềm. M6 giữ nguyên thứ hạng gốc. TV3 bổ sung tìm trong danh mục khi M6 thiếu ứng viên, lọc theo metadata, chấm sở thích và trả nguồn ứng viên. Chế độ tìm kiếm ngữ nghĩa dùng BGE-M3 trên danh sách rút gọn. API hybrid_retrieve thử kết hợp thứ hạng các kênh. Hồ sơ, playlist và lịch sử phản hồi chỉ tồn tại trong phiên.

## Lựa chọn mặc định

Web dùng đường xác định nhanh cho yêu cầu đơn giản. Qwen là tùy chọn cho yêu cầu có sở thích ngữ nghĩa. Kết quả Phase 9 trên 30 playlist có NDCG@10 của M7 là 0,3419, cấu hình M9 được chọn là 0,3414. Chênh lệch ghép cặp −0,00054, CI 95% [−0,0320; 0,0233]. Chưa có bằng chứng LLM cải thiện relevance. Dùng M7 làm mặc định và bật LLM khi cần thử nghiệm.

## Giới hạn

Playlist Zing phản ánh đồng xuất hiện. Nhãn ngôn ngữ và mood có thể yếu, thông tin phiên bản dựa vào tên bài nên không xác nhận được mọi bản live hay cover. Thiếu nhãn giới tính nghệ sĩ nên hỏi lại. Tìm kiếm ngữ nghĩa dùng shortlist, có thể bỏ sót kết quả. Chưa có đánh giá người nghe độc lập cho các sở thích ngữ nghĩa. Chưa đủ căn cứ khẳng định cải thiện relevance của mô hình hybrid. Cần kiểm tra thêm trước khi dùng cho sản phẩm thực tế.


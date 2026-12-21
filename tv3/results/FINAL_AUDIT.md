# Rà soát cuối TV3

## Phạm vi

Nhánh codex/tv3-model. Giữ nguyên V6, TV2 và bộ Test đã khóa. Các kết quả trước vẫn nằm trong thư mục results. Xem RESEARCH_NOTES.md để hiểu cách chia tập và các giới hạn.

## Kiến trúc và lựa chọn

NLU quy tắc phân tích điều kiện cứng, sở thích mềm và tên bài. Bộ nhớ phiên xử lý thêm, thay, cho phép lại, chặn và hoàn tác. M6 của TV2 giữ nguyên. TV3 lọc điều kiện và tìm bổ sung trong danh mục khi thiếu ứng viên. Hybrid tùy chọn kết hợp thứ hạng các kênh TV2 và metadata bằng RRF, có thể bật BGE-M3 trên nhóm ứng viên. Hồ sơ, phản hồi, playlist và bài tiếp theo chạy trong RAM.

Mặc định dùng đường xác định M7. Qwen có thể bật cho yêu cầu có sở thích mềm, với kiểm tra đầu ra và dự phòng. M8, M9 và M10 là cấu hình thử nghiệm. Không có bằng chứng chắc chắn rằng LLM cải thiện NDCG so với M7. Kết quả M10 được ghi riêng khi chạy xong.

## Kiểm tra

- Các vòng suite cuối đạt 59/59 và 60/60 sau khi thêm một ca hồi quy. Các vòng QA đạt 103/103 truy vấn đối kháng, 50/50 phiên và không có lỗi tách phiên. Có thêm 10 phiên kiểm tra độc lập trong QA.
- Benchmark gồm 150 ca. Sau sửa lỗi tiền tố nghệ sĩ, dev 70/70, validation 50/50 theo bản trước, holdout ban đầu 28/30. Lần chẩn đoán sau sửa đạt 29/30. Holdout đã được xem, nên điểm sau sửa không đại diện cho tập chưa từng xem. Một ca tiếng lóng còn khác nhãn.
- Edge đã mở Web Local và kiểm tra đủ 7 tab. Chat hiển thị 10 thẻ, Debug có kênh truy xuất, không ghi nhận lỗi JavaScript trong lượt thử.
- Đo 30 tình huống tổng hợp, không dùng LLM, P50 128,20 ms và P95 590,42 ms. Không thấy ID sai, trùng, rỗng hoặc vi phạm trong các điều kiện được đo. Kết quả có thể chịu ảnh hưởng của các tiến trình chạy đồng thời.
- Thử bộ nhớ trên 20 hội thoại tự viết với nhãn độc lập đạt 20/20, đối chứng xóa bộ nhớ từng lượt đạt 8/20. Các trường hợp không có bài thỏa được tính đúng khi trả thông báo thiếu.

## Chất lượng xếp hạng

Trên 30 playlist giữ riêng cho TV3, NDCG@10 M7 đạt 0,4032, fusion không metadata 0,4100, fusion không sở thích 0,4204 và hybrid đầy đủ 0,3824. BGE trên 10 ca đạt 0,2061. Xem kết quả ghép cặp theo đúng tập con trong evaluation/hybrid_holdout_v1_summary.json và bootstrap_registered_v1.json.

Trên 20 playlist khác, M7 đạt 0,3572, M8 0,3475, M9 0,3349 và quy tắc ưu tiên nghệ sĩ 0,3821. M8 có 2 lượt dự phòng, M9 không có. M9 có P95 khoảng 30,22 giây, vượt mục tiêu tham khảo 15 giây. Trên 12 playlist mới, M10 đạt 0,1373 so với M7 0,1410 và M8 0,1699. M10 có 5 lượt dự phòng. Kết quả có khoảng tin cậy rộng. Lựa chọn mặc định ưu tiên độ ổn định và độ trễ.

Thử nghiệm dùng playlist làm tín hiệu đồng xuất hiện và sở thích nghệ sĩ mô phỏng. Chưa có nhãn đánh giá từ người nghe. Kết quả không chứng minh khả năng cá nhân hóa ngoài phiên.

## Giới hạn

BGE-M3 chỉ tìm trên nhóm tối đa 128 ứng viên. Nhãn mood yếu và thiếu độ phủ; điều kiện phiên bản dựa trên tên bài. Mô hình chưa có dữ liệu lời đầy đủ trong kênh BGE. Web chỉ chạy localhost và lưu phiên trong RAM. Đủ để thử nghiệm mô hình, cần đánh giá người nghe và kiểm tra vận hành thêm trước khi phát triển sản phẩm.

## Thời gian và bàn giao

Toàn bộ phiên goal từ 02:06 đến khoảng 11:18 ngày 21/12/2026 theo giờ Việt Nam, khoảng 9 giờ 12 phút. Người dùng đã bỏ giới hạn thời gian. Các mốc giai đoạn cũ nằm trong phase_timing.csv và phase_timing_v2.csv. Chưa đo riêng đầy đủ thời gian Phase 10–20, nên không thể phân bổ chính xác. Có 12 lỗi trong bug_registry.csv, đều ghi nhận đã sửa trong phạm vi kiểm thử.

Chạy run_test_web.bat để mở Web Local. Nếu cổng 8765 đang có máy chủ cũ, dùng `python -X utf8 -B -m tv3.lab --port 8768 --open` và mở http://127.0.0.1:8768. Máy chủ cũ cần khởi động lại để nạp mã mới. Xem LOCAL_TEST_GUIDE.md để kiểm thử từng tab.


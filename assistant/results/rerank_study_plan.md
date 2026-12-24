# Phase 9 · Thiết kế trước thực nghiệm

Giữ nguyên M6, M7, M8. Thử M9 nhận tiêu đề, nghệ sĩ, nhãn và năm của ba seed cùng thứ hạng M6, RRF và số nguồn M1–M4 hỗ trợ từng ứng viên. Mỗi ứng viên nhận một điểm nguyên 0–9 trong cùng một lượt suy luận. Kiểm tra đúng số lượng, kiểu và miền điểm, lỗi thì dùng M7.

- Dev dùng 10 playlist đầu trong lần relevance_v1. Chọn 1 cặp model và alpha theo NDCG@10 trung bình trên dev. Nếu bằng nhau ưu tiên alpha lớn hơn rồi model nhỏ hơn. Hai model Qwen2.5 0.5B và 3B. Alpha thuộc 0, 0.25, 0.5, 0.75 và 1. Alpha 1 là M7 không gọi LLM.
- Trộn alpha nhân (101 − hạng M6)/100 với (1 − alpha) nhân điểm/9. Hòa thì giữ thứ tự cũ. Để tránh nén hạng khi chỉ lấy 20 bài, chuẩn hóa lại điểm hạng theo min và max thực tế của danh sách sau lọc.
- Tập kiểm tra mới cho TV3 gồm 30 playlist từ Full Validation ngoài toàn bộ 30 playlist lần trước, sắp theo ID rồi lấy mẫu không hoàn lại với seed 3009. Không chạm Full Test. TV2 từng sử dụng Validation nên đây chỉ là kiểm tra giữ riêng cho TV3.
- Cùng ba seed, cùng 20 ứng viên, ưu tiên nghệ sĩ đầu của seed thứ nhất. Chấm trên tất cả target bị ẩn. Chỉ số chính là NDCG@10 của cấu hình chốt trừ M7, bootstrap ghép cặp 10.000 lượt seed 3008. Chỉ nhận cải thiện nếu cận dưới 95% dương. So sánh phụ với M8 chạy lại, quy tắc ưu tiên nghệ sĩ và hai kích thước M9 tại alpha 0.5. Đo Recall, HR, số bài cùng nghệ sĩ, lỗi và độ trễ. Tính cả dự phòng.
- Kiểm tra hội thoại phức tạp riêng bằng các kịch bản nhiều lượt. Không dùng các ca này để chọn alpha hoặc tính NDCG playlist. Không có đánh giá người nghe.

### Điều chỉnh trong khi chạy dev, trước khi chạy holdout

Ở bản mảng điểm (commit 495487b), model 0.5B thường trả cùng một điểm cho toàn danh sách. Lưu riêng pilot phase9_v1 trên dev. Bản chính phase9_v2 dùng khóa cố định A–T cho từng ứng viên, thang điểm có mô tả và chỉ báo khớp nghệ sĩ mong muốn từ metadata. Kiểm tra đủ đúng khóa và không lặp. Dùng duy nhất bản này để chọn model và alpha theo quy tắc ban đầu, kể cả khi điểm không cải thiện. Giữ nguyên split, chỉ số và đối chứng. Mọi phương pháp đều không truy cập đáp án khi sinh thứ tự.

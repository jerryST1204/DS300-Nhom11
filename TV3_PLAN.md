# DS300 · TV3 · Hoàn tất mô hình khuyến nghị hội thoại

Sản phẩm là một module Python nhận câu tiếng Việt, trạng thái phiên và các mã bài mẫu tùy chọn. Kết quả gồm tối đa 10 bài hợp lệ, lý do, thứ hạng M6 và TV3, chế độ thực thi và trạng thái mới. Nếu chưa đủ thông tin, trả câu hỏi làm rõ và các lựa chọn có thật trong danh mục.

## 1. Kiểm tra đầu vào · 30 phút

- [x] Làm trên nhánh riêng từ origin/tv2-models (mốc dd6bf90). Giữ nguyên V6, trọng số, cấu hình và Test TV2. Đọc tv2/docs/handoff_tv3.md.
- [x] Chạy các lệnh bên dưới. Xác định LLM có thể gọi, giới hạn tài nguyên và thời gian phản hồi. Không ghi khóa vào mã hay nhật ký. Nếu chưa có LLM, tiếp tục phần độc lập và ghi rõ phần chưa kiểm chứng.
- [x] Chốt trước bộ 30 tình huống và tiêu chí ở mục 5. Dùng ví dụ khác để phát triển.

### Kết quả Phase 1

Python 3.14.5, pip check, V6, tv2.verify, 45 kiểm thử đơn vị, kiểm thử tích hợp và suggest có giải thích đều đạt. Recall@100 trên 341 truy vấn Validation là 58,79% với M6 và 59,68% với biến thể metadata. Giữ M6 mặc định.

Ollama qwen2.5:3b trên RTX 3050 Ti 4 GB quá hạn 90 giây ở lượt thử đầu. Thử CPU với yêu cầu JSON ngắn hơn thành công hai lần, tổng 6,11 giây (nạp 5,02 giây) và 0,59 giây khi đã nạp. Ưu tiên CPU cho lần thử Phase 4. Cần đo lại với 20 ứng viên thật.

[30 ca đã chốt](tv3/tests/cases.csv) gồm 6 nhóm. Dấu | tách lượt, mã bài đứng riêng là đầu vào đã chọn. Ca 27–30 giả lập lỗi theo cột expected. Đã kiểm tra số lượng, nhóm và mã bài tham chiếu. Chưa chạy trên TV3.

## 2. Hiểu câu tiếng Việt và tìm bài mẫu · 90 phút

- [ ] Chuẩn hóa Unicode, dấu tiếng Việt, đ/Đ và bí danh. Tìm theo tên bài và nghệ sĩ trên Full. Ưu tiên khớp chính xác, hỏi lại khi trùng tên.
- [ ] Tách điều kiện bắt buộc, phủ định và sở thích mềm. Hỗ trợ nghệ sĩ, thể loại, ngôn ngữ, năm công bố trên Zing. Mở rộng cách diễn đạt thành từ khóa đối chiếu được với catalog. Mood thử nghiệm chỉ là tín hiệu mềm.
- [ ] Nếu chưa có mã bài, đề xuất tối đa 3 bài khớp để xác nhận. Nếu chỉ có tâm trạng và thiếu bằng chứng, hỏi thêm nghệ sĩ hoặc bài mẫu. Không truyền danh sách rỗng cho M6.

## 3. Quản lý hội thoại và lấy ứng viên · 60 phút

- [ ] Giữ trạng thái riêng từng phiên. Hỗ trợ đổi sở thích, bỏ thể loại, thích, bỏ qua, yêu cầu thêm và đặt lại. Phân biệt yêu cầu thay thế với bổ sung. Hỏi lại nếu có mâu thuẫn.
- [ ] Khởi tạo MusicRecommender() một lần. Gọi suggest(seed_ids, top_k=100, explain=True). Giữ rank M6, reason, evidence và version_label. Không sắp lại theo điểm MMR.
- [ ] Loại bài mẫu, trùng, bị chặn, đã xuất hiện khi yêu cầu thêm và bài không xác minh được điều kiện bắt buộc. Nếu thiếu 10 bài, trả ít hơn và đề nghị nới điều kiện.

## 4. Xếp hạng lại bằng LLM có ràng buộc · 90 phút

- [ ] Chọn tối đa 20 bài đầu sau lọc. Chỉ gửi yêu cầu liên quan và metadata cần thiết. LLM trả thứ tự ID dạng JSON. Kiểm tra đúng kiểu, đủ ID, không trùng, không ngoài danh sách.
- [ ] Lấy Top 10, gắn lại metadata từ catalog. Giải thích riêng bằng chứng M6 và điều kiện khớp ở TV3. Không suy diễn cảm xúc hoặc lý do thiếu căn cứ.
- [ ] Nếu quá hạn, lỗi kết nối, sai cấu trúc hay sai ID, dùng thứ tự M6 sau lọc. Ghi nguyên nhân và chế độ. Kiểm thử bằng phản hồi giả tách biệt với lượt gọi thật.

## 5. Đánh giá và chốt mô hình · 90–120 phút

- [ ] Mỗi nhóm 5 tình huống gồm tên bài, không dấu hoặc trùng tên, không có bài mẫu, nhiều lượt, phủ định hoặc mâu thuẫn, lỗi hoặc ngoài danh mục. Đặt trước điều kiện mong đợi, trường hợp cần hỏi lại và trường hợp hợp lệ khi trả rỗng.
- [ ] So sánh M6 gốc, M6 sau lọc và M6 sau lọc có LLM với cùng seed và tập ứng viên ban đầu. Đánh giá riêng bước tìm seed. Để đo riêng tác động LLM, so sánh trên cùng danh sách tối đa 20 bài sau lọc.
- [ ] Đo tỷ lệ thỏa điều kiện, ID hợp lệ, trùng, bài bị cấm, số bài trả về, hỏi lại đúng, kết quả rỗng, tỷ lệ dự phòng và độ trễ p50/p95. Tách lượt có LLM thật. Không tính trả rỗng là thỏa điều kiện. Đánh giá sở thích mềm cần người chấm, chưa chấm thì chưa kết luận LLM tốt hơn.
- [ ] Lưu cấu hình, phiên bản mô hình, câu lệnh tái chạy, kết quả từng ca và tổng hợp trong tv3/results/. Giữ kết quả trước và sau sửa. Không dùng Recall@100 của TV2 làm kết quả TV3.
- [ ] Điều kiện chốt đầu ra TV3 gồm 0 ID bịa, 0 bài trùng trong một lượt, 0 bài bị cấm, phiên độc lập và xử lý được lỗi LLM. Chỉ đánh dấu hoàn tất phần LLM khi có lượt gọi thật được kiểm chứng.

## Kiểm tra nền từ gốc nhánh TV2

~~~powershell
python -m pip check
python -B scripts/validate.py
python -B -m tv2.verify
python -X utf8 -B -m unittest discover -s tv2/tests
python -X utf8 -B -m unittest tv2.tests.integration -v
python -X utf8 -B -m tv2.recommender --explain
~~~

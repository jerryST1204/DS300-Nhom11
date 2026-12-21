# DS300 · TV3 · Hoàn tất mô hình khuyến nghị hội thoại

Sản phẩm là một module Python nhận câu tiếng Việt, trạng thái phiên và các mã bài mẫu tùy chọn. Kết quả gồm tối đa 10 bài hợp lệ, lý do, thứ hạng M6 và TV3, chế độ thực thi và trạng thái mới. Nếu chưa đủ thông tin, trả câu hỏi làm rõ và các lựa chọn có thật trong danh mục.

Đã hoàn thành 8 phase triển khai. Xem [kết quả và giới hạn](tv3/results/README.md) cùng [cách gọi mô hình](tv3/README.md). Các mốc phút dưới đây là dự kiến ban đầu. Chưa có đánh giá của người nghe.

## 1. Kiểm tra đầu vào · 30 phút

- [x] Làm trên nhánh riêng từ origin/tv2-models (mốc dd6bf90). Giữ nguyên V6, trọng số, cấu hình và Test TV2. Đọc tv2/docs/handoff_tv3.md.
- [x] Chạy các lệnh bên dưới. Xác định LLM có thể gọi, giới hạn tài nguyên và thời gian phản hồi. Không ghi khóa vào mã hay nhật ký. Nếu chưa có LLM, tiếp tục phần độc lập và ghi rõ phần chưa kiểm chứng.
- [x] Chốt trước bộ 30 tình huống và tiêu chí ở mục 8. Dùng ví dụ khác để phát triển.

### Kết quả Phase 1

Python 3.14.5, pip check, V6, tv2.verify, 45 kiểm thử đơn vị, kiểm thử tích hợp và suggest có giải thích đều đạt. Recall@100 trên 341 truy vấn Validation là 58,79% với M6 và 59,68% với biến thể metadata. Giữ M6 mặc định.

Ollama qwen2.5:3b trên RTX 3050 Ti 4 GB quá hạn 90 giây ở lượt thử đầu. Thử CPU với yêu cầu JSON ngắn hơn thành công hai lần, tổng 6,11 giây (nạp 5,02 giây) và 0,59 giây khi đã nạp. Ưu tiên CPU cho lần thử Phase 6. Cần đo lại với 20 ứng viên thật.

[30 ca đã chốt](tv3/tests/cases.csv) gồm 6 nhóm. Dấu | tách lượt, mã bài đứng riêng là đầu vào đã chọn. Ca 27–30 giả lập lỗi theo cột expected. Đã kiểm tra số lượng, nhóm và mã bài tham chiếu. Chưa chạy trên TV3.

## 2. Hiểu truy vấn tiếng Việt · hoàn thành

- [x] Dùng một đối tượng `MusicNLU` từ `tv3.nlu` cho nhiều lượt. `parse(text)` trả dict chuyển được sang JSON. Từ điển V6, Unicode và regex chạy cục bộ. `parse(text, use_llm=True)` chỉ gọi Ollama khi không nhận diện được ý định và thuộc tính. Lỗi thì hỏi lại.
- [x] Tách tên bài, nghệ sĩ, nghệ sĩ tương tự, ý định, điều kiện bắt buộc, sở thích mềm, phủ định và xung đột cơ bản. Ngôn ngữ là danh sách. Năm tính cả hai biên sau khi quy đổi. Mood và bối cảnh là tín hiệu mềm.
- [x] `python -B -X utf8 -m unittest discover -s tv3/tests` đạt 12/12. Kiểm tra phát triển riêng, chưa dùng 30 ca cuối. Cách diễn đạt ngoài từ điển có thể bị bỏ sót. Chưa đo độ chính xác tổng quát.

## 3. Semantic Expansion và Seed Retrieval

- [x] Ánh xạ tên, bí danh và track ID tới catalog, xử lý tên gần đúng và hỏi lại khi trùng. Mở rộng ngữ nghĩa, thử BGE-M3 nếu phù hợp.
- [x] Nếu chưa có mã bài, đề xuất tối đa 3 bài khớp để xác nhận. Nếu chỉ có tâm trạng và thiếu bằng chứng, hỏi thêm nghệ sĩ hoặc bài mẫu. Không truyền danh sách rỗng cho M6.

SeedFinder.parse và find dùng danh mục V6, tần suất Train và nhãn yếu từ mood_pilot.csv. Chỉ tự nhận ID hoặc tên khớp duy nhất. Tên gần đúng và gợi ý theo metadata cần xác nhận. Mở rộng theo từ điển ngữ cảnh. Thử BGE-M3 trên CPU với 3 cụm và 5 nhãn trong 3,24 giây. Cosine cao nhất lần lượt là năng động 0,561 (tập gym chạy bộ), thư giãn 0,621 (ngồi học tập trung), hoài niệm 0,783 (nhớ về ngày xưa). Mẫu nhỏ nên chưa bật BGE-M3 mặc định. Không so trực tiếp vector BGE-M3 với Emotion V6 khác không gian.

## 4. Quản lý hội thoại

- [x] Giữ trạng thái riêng từng phiên. Hỗ trợ đổi sở thích, bỏ thể loại, thích, bỏ qua, yêu cầu thêm và đặt lại. Phân biệt yêu cầu thay thế với bổ sung. Hỏi lại nếu có mâu thuẫn.

Mỗi phiên tạo một Conversation(finder), dùng chung SeedFinder. Gọi turn(text), xử lý clarify, confirm, reset và feedback trước. Chỉ chuyển sang M6 khi status là ready. Sau khi thực sự trả kết quả, gọi record(danh_sách_ID) để cập nhật bài đã thấy. Danh sách excluded_ids chỉ áp dụng khi lọc đầu ra. Bộ nhớ nằm trong RAM.

Đo 20 lượt mỗi câu, sau khởi tạo 2,12 giây. P50 và P95 tính bằng ms, chưa gồm M6 và LLM.

| Tình huống | P50 | P95 |
|---|---:|---:|
| Tên bài kèm nghệ sĩ | 0,136 | 0,205 |
| Tên gần đúng | 47,819 | 65,637 |
| Nhạc Việt để học bài | 131,239 | 164,190 |
| Gợi ý tiếp khi đã có bài mẫu | 0,078 | 0,106 |

## 5. Lấy và lọc ứng viên

- [x] Khởi tạo MusicRecommender() một lần. Gọi suggest(seed_ids, top_k=100, explain=True). Giữ rank M6, reason, evidence và version_label. Không sắp lại theo điểm MMR.
- [x] Loại bài mẫu, trùng, bị chặn, đã xuất hiện khi yêu cầu thêm và bài không xác minh được điều kiện bắt buộc. Nếu thiếu 10 bài, trả ít hơn và đề nghị nới điều kiện.

## 6. Xếp hạng lại bằng LLM có ràng buộc · 90 phút

- [x] Chọn tối đa 20 bài đầu sau lọc. Chỉ gửi yêu cầu liên quan và metadata cần thiết. LLM trả thứ tự ID dạng JSON. Kiểm tra đúng kiểu, đủ ID, không trùng, không ngoài danh sách.
- [x] Lấy Top 10, gắn lại metadata từ catalog. Giải thích riêng bằng chứng M6 và điều kiện khớp ở TV3. Không suy diễn cảm xúc hoặc lý do thiếu căn cứ.
- [x] Nếu quá hạn, lỗi kết nối, sai cấu trúc hay sai ID, dùng thứ tự M6 sau lọc. Ghi nguyên nhân và chế độ. Kiểm thử bằng phản hồi giả tách biệt với lượt gọi thật.

## 7. Giải thích

- [x] Đối chiếu bằng chứng M6 và điều kiện TV3, giữ hai thứ hạng và chuẩn hóa JSON.

## 8. Đánh giá và chốt mô hình · 90–120 phút

- [x] Mỗi nhóm 5 tình huống gồm tên bài, không dấu hoặc trùng tên, không có bài mẫu, nhiều lượt, phủ định hoặc mâu thuẫn, lỗi hoặc ngoài danh mục. Đặt trước điều kiện mong đợi, trường hợp cần hỏi lại và trường hợp hợp lệ khi trả rỗng.
- [x] So sánh M6 gốc, M6 sau lọc và M6 sau lọc có LLM với cùng seed và tập ứng viên ban đầu. Đánh giá riêng bước tìm seed. Để đo riêng tác động LLM, so sánh trên cùng danh sách tối đa 20 bài sau lọc.
- [x] Đo tỷ lệ thỏa điều kiện, ID hợp lệ, trùng, bài bị cấm, số bài trả về, hỏi lại đúng, kết quả rỗng, tỷ lệ dự phòng và độ trễ p50/p95. Tách lượt có LLM thật. Không tính trả rỗng là thỏa điều kiện. Đánh giá sở thích mềm cần người chấm, chưa chấm thì chưa kết luận LLM tốt hơn.
- [x] Lưu cấu hình, phiên bản mô hình, câu lệnh tái chạy, kết quả từng ca và tổng hợp trong tv3/results/. Giữ kết quả trước và sau sửa. Không dùng Recall@100 của TV2 làm kết quả TV3.
- [x] Điều kiện chốt đầu ra TV3 gồm 0 ID bịa, 0 bài trùng trong một lượt, 0 bài bị cấm, phiên độc lập và xử lý được lỗi LLM. Chỉ đánh dấu hoàn tất phần LLM khi có lượt gọi thật được kiểm chứng.

## Kiểm tra nền từ gốc nhánh TV2

~~~powershell
python -m pip check
python -B scripts/validate.py
python -B -m tv2.verify
python -X utf8 -B -m unittest discover -s tv2/tests
python -X utf8 -B -m unittest tv2.tests.integration -v
python -X utf8 -B -m tv2.recommender --explain
~~~

## 9. Chấm điểm và kết hợp LLM · đã thực hiện

- [x] Thêm seed và bằng chứng xếp hạng vào prompt. Dùng điểm theo khóa từng bài, kiểm tra miền và kết hợp thứ hạng M6.
- [x] So sánh 0.5B với 3B, chọn alpha trên dev, khóa cấu hình, đánh giá 30 playlist giữ riêng cho TV3 và chạy 8 hội thoại.
- [x] Lưu [kết quả](tv3/results/README.md) và [hướng dẫn chạy](tv3/README.md). Chưa chứng minh tăng NDCG@10 so với M7. M9 là lựa chọn thử nghiệm.


---

# TV3 · Trạng thái Phase 10–20

## Cập nhật kiểm chứng cuối

Đã thêm đánh giá hybrid, bộ nhớ và M10 trên các tập riêng cho TV3. Kết quả không đủ chứng minh LLM cải thiện relevance. M7 tiếp tục là mặc định. Xem [kiểm toán cuối](tv3/results/FINAL_AUDIT.md) và [phương pháp](tv3/results/RESEARCH_NOTES.md).

| Phase | Kết quả |
|---|---|
| 10 | Benchmark 150 truy vấn, nhãn thủ công và tách nhóm dev/validation/holdout |
| 11 | Bộ nhớ phiên, số lượng, thêm và cho phép lại điều kiện, loại bài, kiểm tra tên nghệ sĩ |
| 12 | BGE-M3 local trên shortlist metadata, cache RAM, thử thực tế |
| 13 | M6 giữ nguyên, tìm bổ sung danh mục và API kết hợp thứ hạng |
| 14 | Chấm sở thích dựa trên metadata và nhãn mood yếu |
| 15 | Hồ sơ phiên, phản hồi, playlist và bài tiếp theo |
| 16 | Định tuyến tùy chọn theo truy vấn, fallback khi LLM lỗi |
| 17 | Web local 7 tab, chạy bằng run_test_web.bat |
| 18 | Đo vận hành và lưu kết quả Phase 9; chưa có nhãn người nghe cho đánh giá relevance mới |
| 19 | Bộ đối kháng, hội thoại ngẫu nhiên, kiểm tra tách phiên và hồi quy |
| 20 | Tài liệu, kết quả, kiểm tra Git và bàn giao |

Xem [kết quả và giới hạn](tv3/results/FINAL_AUDIT.md), [hướng dẫn local](LOCAL_TEST_GUIDE.md). Mục tiêu nghiên cứu về cải thiện relevance của LLM còn cần đánh giá độc lập. Chưa triển khai sản phẩm production.


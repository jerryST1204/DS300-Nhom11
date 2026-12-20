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

## Kiểm tra relevance trên playlist Validation

**Chưa có bằng chứng Qwen2.5:3B cải thiện NDCG@10 so với M7.** [Tiêu chí chốt trước](relevance_plan.md) ở commit 709de92. [Thứ tự thực tế](relevance_v1.jsonl) và [điểm theo playlist](relevance_v1_scores.json) cho phép kiểm tra lại.

Thử nghiệm lấy 30 trong 341 playlist Full Validation với seed ngẫu nhiên 3008. Ba bài đầu vào xác định cùng 20 ứng viên cho từng phương pháp. Mô phỏng ưu tiên nghệ sĩ đầu tiên của bài mẫu thứ nhất. Dùng toàn bộ bài bị ẩn làm đáp án, kể cả khi không xuất hiện trong 20 ứng viên. Có 3 playlist không có đáp án trong nhóm và 22 playlist có ít nhất một ứng viên cùng nghệ sĩ. Qwen nhận metadata ứng viên và tên nghệ sĩ ưu tiên, không nhận danh sách đáp án hoặc trực tiếp ba bài mẫu. Quy tắc đối chứng ưu tiên bài có nghệ sĩ đó và giữ thứ tự M7 trong mỗi nhóm.

| Cấu hình | NDCG@10 | Recall@10 | HR@10 | Số bài cùng nghệ sĩ trong Top 10 |
|---|---:|---:|---:|---:|
| M7 | 0,3664 | 30,32% | 80,00% | 3,67 |
| M8 có dự phòng | 0,3294 | 25,76% | 83,33% | 3,73 |
| Quy tắc ưu tiên nghệ sĩ | 0,4115 | 31,80% | 80,00% | 4,47 |

M8 thắng 6, hòa 17, thua 7 theo NDCG@10. Chênh lệch trung bình M8 trừ M7 là −0,0370, khoảng bootstrap ghép cặp 95% [−0,0861, +0,0054] sau 10.000 lần lấy mẫu. Chưa đủ bằng chứng cho cả cải thiện lẫn suy giảm. HR@10 tăng từ 24 lên 25 playlist có ít nhất một đáp án, chưa đủ để kết luận chất lượng xếp hạng tăng.

6/30 lần Qwen trả ID trùng, sử dụng lại M7. Độ trễ bước xếp hạng P50 là 14,59 giây và P95 là 25,55 giây. Hai phân tích bổ sung đều giữ nguyên chiều chênh lệch NDCG. Chỉ xét 24 lượt trả hoán vị hợp lệ cho −0,0463. Loại 2 playlist có nhãn chung “Nhiều nghệ sĩ” cho −0,0397.

Kết quả chỉ áp dụng cho cấu hình này và yêu cầu mô phỏng. Validation từng được dùng chọn tham số TV2. Đáp án playlist đo mức phù hợp với các bài đồng xuất hiện. Muốn đánh giá người nghe, cần chấm mù các danh sách cùng truy vấn với thứ tự hiển thị ngẫu nhiên. Giữ M7 làm mốc và M8 ở mức thử nghiệm.

Tính lại điểm từ bản lưu bằng `python -X utf8 -B -m tv3.score_relevance relevance_v1`. Để gọi lại Ollama, chạy `python -X utf8 -B -m tv3.relevance relevance_repeat` rồi chấm tên `relevance_repeat`.

## Phase 9 · Xếp hạng bằng điểm Qwen và hạng M6

**M9 chưa cải thiện NDCG@10 so với M7 trên 30 playlist giữ riêng.** Cấu hình chọn ở [commit 63dfa08](https://github.com/jerryST1204/DS300-Nhom11/commit/63dfa08) dùng Qwen2.5:3B, 75% điểm thứ hạng M6 và 25% điểm LLM. Thử nghiệm chạy cục bộ bằng Ollama CPU, cùng 20 ứng viên cho mỗi playlist. Toàn bộ cấu hình dùng ba seed và cùng yêu cầu mô phỏng ưu tiên nghệ sĩ đầu tiên của seed thứ nhất. Qwen nhận thêm metadata của ba seed, thứ hạng M6, hạng RRF, số mô hình hỗ trợ và cờ khớp nghệ sĩ. M8 giữ nguyên prompt gốc. Vì thay đổi đồng thời nhiều thành phần, thí nghiệm không xác định riêng đóng góp của từng thành phần.

### Tách dữ liệu và chọn cấu hình

[Thiết kế](phase9_plan.md) sử dụng 10 playlist từ thí nghiệm trước để phát triển. Bản thử [mảng điểm](phase9_v1/selection.json) gặp tình trạng đồng điểm trên toàn bộ 20 bài ở 9/10 playlist với 0.5B và 2/10 với 3B. Trước khi chạy holdout, nhóm chuyển sang JSON có khóa cố định A–T và bổ sung hướng dẫn chấm. Trong [bản khóa](phase9_v2/selection.json), số lượt đồng điểm giảm còn 4/10 và 0/10. NDCG@10 trên dev của cấu hình chọn đạt 0,4493 so với 0,4321 của M7.

Tập giữ riêng gồm 30 playlist Validation khác toàn bộ 30 playlist của relevance_v1. Đây là các playlist chưa dùng điều chỉnh TV3, vẫn thuộc Validation từng dùng chọn tham số TV2. Không huấn luyện lại TV2, không chấm lại Test và không có dữ liệu người dùng mới.

### Kết quả trên tập giữ riêng

| Cấu hình | NDCG@10 | Recall@10 | HR@10 | Số bài cùng nghệ sĩ trong Top 10 |
|---|---:|---:|---:|---:|
| M7 | 0,3419 | 24,56% | 73,33% | 3,83 |
| M8 xếp lại bằng ID | 0,3248 | 24,48% | 73,33% | 3,97 |
| Ưu tiên nghệ sĩ bằng quy tắc | 0,3662 | 25,79% | 76,67% | 4,57 |
| M9 0.5B, alpha 0,5 | 0,3161 | 24,56% | 73,33% | 3,83 |
| M9 3B, alpha 0,5 | 0,3319 | 21,46% | 66,67% | 4,23 |
| M9 3B, alpha 0,75 đã chọn | 0,3414 | 24,90% | 70,00% | 4,07 |

[Điểm từng playlist và bootstrap](phase9_v2/summary.json) dùng 10.000 lần lấy mẫu ghép cặp. Với chỉ số chính, M9 trừ M7 bằng −0,00054, khoảng 95% [−0,03201, +0,02328], 9 thắng, 16 hòa, 5 thua. Một ví dụ là IPEYCuDJcvx. Bài đúng Z9UDCD7D cùng nghệ sĩ bị Qwen chấm 1/9 và tụt từ hạng 1 xuống 2, làm NDCG giảm từ 1 xuống 0,6309. Giữ nguyên ca này trong trung bình.

So sánh phụ M9 đã chọn trừ M8 đạt +0,01656 [−0,02625, +0,05701]. So sánh 3B và 0.5B tại cùng alpha 0,5 đạt +0,01572 [−0,02697, +0,05713]. Cả hai khoảng đều chứa 0. Quy tắc nghệ sĩ đứng đầu theo điểm trung bình trong tình huống mô phỏng này. Chưa có bằng chứng để suy rộng sang mọi loại truy vấn. Kiểm tra độc lập 180 giá trị NDCG@10 với scikit-learn khớp trong sai số 1e-10.

| Bước LLM | P50 | P95 | Lượt dự phòng | Lượt đồng điểm toàn bộ |
|---|---:|---:|---:|---:|
| [M8 3B](phase9_v2/holdout_m8.jsonl) | 19,31 s | 26,50 s | 1/30 do lặp ID | Không áp dụng |
| [M9 0.5B](phase9_v2/holdout_small.jsonl) | 9,56 s | 13,35 s | 0/30 | 6 |
| [M9 3B](phase9_v2/holdout_large.jsonl) | 31,36 s | 40,23 s | 1/30 quá hạn | 1 |

Điểm 0–9 có thể trùng hợp lệ. M9 không sinh ID, nhưng điểm hợp lệ về cấu trúc chưa đảm bảo xếp hạng có ích. Tất cả lượt dự phòng đều giữ M7 và được tính vào kết quả. Thời gian đo riêng bước LLM theo từng lô, có ảnh hưởng của tải máy và thời gian nạp. Khuyến nghị giữ M7 khi cần phản hồi nhanh, dùng quy tắc nếu người dùng nêu rõ nghệ sĩ, giữ M9 làm cấu hình thực nghiệm. Chưa có chấm mù của người nghe.

### Hội thoại nhiều lượt

[8 hội thoại](phase9_v2/dialogues.json) kiểm tra kết hợp điều kiện, tên trùng, thay đổi sở thích, phủ định, phản hồi và reset. Lượt tạo ngữ cảnh dùng M7 để cố định lịch sử. Lượt cuối bật M9 khi đủ ứng viên. Cả 8/8 đạt điều kiện kiểm tra trạng thái và lọc. 5 lượt trả 10 bài qua M9, 2 lượt hỏi lại và 1 lượt hết ứng viên khi chuyển sang tiếng Anh. Đây là kiểm thử chức năng, chưa đo chất lượng cảm xúc. Thời gian Phase 9 tính đến khi kết thúc kiểm thử cuối, gồm cả suy luận CPU.

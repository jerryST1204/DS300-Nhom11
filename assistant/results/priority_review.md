# Kết quả bốn ưu tiên TV3

## Kết luận bàn giao

NLU đã sửa các lỗi ngữ cảnh và có kiểm thử hồi quy. M7 tăng đa dạng nghệ sĩ, có thể giảm NDCG so với M6. M8 chưa chứng minh cải thiện ổn định và mất thêm thời gian gọi Qwen. Giữ M7 mặc định khi ưu tiên đa dạng, cho phép chọn M6 khi ưu tiên thứ hạng và giữ M8 ở chế độ nghiên cứu. Tập Apple Music và NhacCuaTui cung cấp nguồn playlist bên ngoài, vẫn chịu thiên lệch chọn nguồn. Chưa có điểm người nghe thật.

Đã sửa nhánh dự phòng để dùng cùng thứ tự đa dạng hóa của M7 khi LLM lỗi. Trang so sánh cũng dùng cùng quy tắc và truyền bài mẫu vào M8. Tính lại từ thứ hạng đã lưu cho thấy NDCG và Recall của so sánh V3 không đổi; số nghệ sĩ trung bình M8 là 4,96 sau khi áp dụng dự phòng. Xem `evaluation/final_comparison.json`.

### Thu và chấm điểm người nghe

Trong PowerShell tại thư mục gốc, tạo biểu mẫu nếu chưa có bằng hai lệnh sau. Các tệp được tạo trong `.work` và không đưa lên Git.

```powershell
python -X utf8 -B -m tv3.listener_study prepare --apple
python -X utf8 -B -m tv3.listener_study form --apple
```

Để phân công ngắn hơn, dùng `python -X utf8 -B -m tv3.listener_study form --apple --parts 11`. Mỗi tệp `listen_part_01.html` đến `listen_part_11.html` chứa 3 nhóm truy vấn không trùng nhau. Phân công để mỗi nhóm được nhiều người chấm độc lập. Có thể gửi riêng từng tệp HTML cho người chấm. Lệnh không ghi đè các phần đã tạo.

Mở `.work/listener_study_apple/listen.html`. Mỗi người tự chọn mã, nghe bài mẫu và chấm từng bài từ 0 đến 3. Chỉ xuất các nhóm đã chấm đủ. Có thể chia nhóm cho nhiều người, nên phân công trước để có nhiều người chấm cùng một nhóm. Không chia sẻ `key.json` cho người chấm. Giữ các CSV tải về trong thư mục riêng rồi chạy lệnh sau với đường dẫn thực tế.

```powershell
python -X utf8 -B -m tv3.listener_study score --apple --ratings .\ratings_L01.csv .\ratings_L02.csv --output listener_apple.json
```

Điểm này phản ánh mức phù hợp với bài mẫu do người tham gia chấm trên tập ứng viên được đưa vào biểu mẫu. Chỉ kết luận sau khi có điểm thật. Lệnh `prepare` bảo vệ tệp đã có, vì vậy nếu biểu mẫu đã được tạo thì mở trực tiếp và bỏ qua lệnh này.

### Đối chiếu điểm công khai

[SiTunes](https://github.com/JiayuLi-997/SiTunes_dataset) có điểm chấm trong ba giai đoạn với 2.006 lượt. Đối chiếu 936 dòng metadata bằng tên bài và nghệ sĩ đã chuẩn hóa với danh mục Zing cho 0 bài ghép duy nhất. Vì vậy chưa dùng được điểm này để so M7 và M8. Phép ghép chính xác có thể bỏ sót tên phiên bản khác nhau. Xem `evaluation/situnes_overlap.json`. Chạy `python -X utf8 -B -m tv3.situnes_overlap` để kiểm tra lại; dữ liệu nguồn được lưu tạm trong `.work/situnes`.

## 1. NLU

Kiểm tra luồng thật sau sửa trên 5 hội thoại tự soạn, tổng cộng 15 lượt, đạt 15/15 trạng thái điều kiện dự kiến. Các bài trả về không vi phạm điều kiện đã phân tích và không lặp trong từng phiên. Một lượt thiếu bài vì danh mục không có bài tiếng Anh với năm phát hành trước 2010 đã xác minh. Đây là kiểm tra hồi quy tự soạn. Xem `evaluation/followup_audit.json` và chạy `python -X utf8 -B -m tv3.followup_audit`.

Đã sửa việc cập nhật khi bỏ một ràng buộc, chuyển nghệ sĩ từ được chọn sang bị loại và ưu tiên nghệ sĩ ở lượt sau. Các ca kiểm thử nằm trong `tv3/tests/test_followup_constraints.py`.

Kiểm tra bổ sung các lượt bỏ giới hạn năm/ngôn ngữ, đổi số lượng và chấp nhận cả tiếng Việt lẫn tiếng Anh. Với “không chỉ pop mà còn jazz”, hệ thống giữ cả hai thể loại. Bộ kiểm thử TV3 hiện đạt 86/86.

Quy tắc nhận diện thêm các cụm chỉ hoàn cảnh học, làm việc, ngủ, vận động, di chuyển, tiệc, mưa và cưới. Ví dụ “Nhạc để làm bài lúc khuya” nhận `study`, `night`. Các điều kiện bắt buộc tiếp tục do quy tắc xử lý.

Trên 30 câu tự soạn sau sửa, quy tắc và quy tắc + Qwen cùng đạt 30/30 nhãn hoàn cảnh theo tiêu chí nhãn mong đợi có mặt. Có 3 lượt gọi Qwen. Đây là kiểm tra hồi quy nhỏ, có một số cách diễn đạt đã xuất hiện trong thử nghiệm trước. Kết quả không chứng minh Qwen hơn quy tắc hoặc độ đúng toàn hội thoại. Bộ 28 câu trước sửa và kết quả Qwen được lưu riêng trong `evaluation/nlu_paraphrases.jsonl`.

Trên phần `play_music` tiếng Việt của MASSIVE 1.0, kiểm tra trích xuất thể loại đạt 165/166 câu, gồm 31/31 câu có nhãn thể loại hỗ trợ. Một số nhãn ngoài phạm vi ánh xạ đã bị loại. Có dùng lỗi từ tập này để sửa quy tắc, do đó đây là kết quả chẩn đoán. [Nguồn và giấy phép](../fixtures/massive/README.md).

Kiểm tra bổ sung trên phân vùng train của MASSIVE đạt 558/563 câu khớp hoàn toàn sau khi lọc nhãn ngoài phạm vi. Precision/recall theo nhãn thể loại là 0,936/1,000. Một số tên playlist và nhãn mô tả chứa từ chỉ thể loại. Hệ thống hiện yêu cầu làm rõ khi người dùng nhắc danh sách phát cá nhân chưa truy cập được. Đây là phân tích trên train, chưa phải xác nhận độc lập cho thay đổi này.

## 2. M7

Trên 27 playlist NhacCuaTui đợt V3, đa dạng nghệ sĩ tăng từ 4,63 lên 6,11 nghệ sĩ/Top 10 so với M6, NDCG@10 giảm từ 0,1338 xuống 0,1149. Khoảng bootstrap 95% cho chênh lệch NDCG là [-0,0406; -0,0025]. Đây là đánh đổi cần theo dõi. Thử nghiệm riêng trên 11 playlist đợt trước với nhãn mood giả lập `sad`, `relaxing`, `energetic` có trong `evaluation/m7_ablation.json`. Ưu tiên mood có thể tăng số nhãn khớp nhưng giảm NDCG; nhãn yếu chỉ phủ một phần danh mục. Tùy chọn đa dạng được bỏ qua khi người dùng chỉ định nghệ sĩ.

Sau chẩn đoán, M7 chỉ tìm bài thay thế trong bốn vị trí kế tiếp. Trên V3, NDCG đạt 0,1334 và số nghệ sĩ Top 10 tăng từ 4,81 lên 5,37 theo cách đếm nghệ sĩ chính của phép kiểm mới. Thử nghiệm trên V3 có dùng để chọn thay đổi nên số liệu mang tính chẩn đoán. Phép thử xác nhận chỉ có một playlist và không có đáp án trong nhóm ứng viên. Kết quả mood trên 27 playlist nằm trong `evaluation/m7_ablation_v3.json`.

## 3. M8

Trên cùng 27 playlist V3 và cùng nhóm ứng viên, M8 đạt NDCG@10 0,1157, M7 đạt 0,1149. Chênh lệch M8 trừ M7 là 0,0008, khoảng bootstrap ghép cặp 95% [-0,0470; 0,0504]. M8 dự phòng 2/27 lượt, P95 khoảng 21,73 giây. Chưa có bằng chứng M8 tốt hơn. Giữ M7 mặc định, M8 tùy chọn nghiên cứu.

Thử riêng với sở thích nghệ sĩ giả lập từ bài mẫu đầu tiên, M8 đạt 0,1918 và M7 đạt 0,1567. Một playlist cải thiện, 10 hòa, 1 lượt dự phòng. Khoảng tin cậy chênh lệch [0; 0,1055]. Xem `evaluation/nct_artist_summary.json`. Hai điều kiện thử có nhóm ứng viên khác nhau nên không so điểm trực tiếp giữa hai điều kiện.

Đã bổ sung metadata bài mẫu vào prompt M8. Trên 27 playlist V3, bản này đạt NDCG@10 0,1265 so với 0,1157 của M8 cũ. Chênh lệch 0,0108, khoảng 95% [-0,0413; 0,0622], 1 lượt dự phòng. Đây là phân tích chẩn đoán dùng lại V3, cần tập mới để xác nhận. Chạy `python -X utf8 -B -m tv3.seed_rerank_study` để tái lập với cùng model.

So với M7 hiện tại, M8 có bài mẫu đạt 0,1265 và M7 đạt 0,1334, chênh lệch -0,0069, khoảng 95% [-0,0171; 0,0002]. Giữ M7 mặc định. Xem `evaluation/final_comparison.json`.

## 4. Nguồn độc lập và người nghe

Đã cố định 273 URL playlist công khai NhacCuaTui V3 từ 5 trang mỗi thể loại bằng thứ tự băm. Đối chiếu tên bài và tập nghệ sĩ với ZingMP3, bỏ playlist có dưới 4 bài ghép hoặc Jaccard từ 0,9 với playlist hiện có và đợt trước. Còn 27 playlist, 17 playlist không có bài đích trong 20 ứng viên. Mỗi playlist dùng 3 bài mẫu, phần còn lại là đáp án đồng xuất hiện. Nguồn độc lập theo nền tảng, song danh mục vẫn là ZingMP3 và việc ghép chính xác gây thiên lệch. Chưa thể kết luận trên toàn bộ nhạc Việt. Recall trung bình của 20 và 100 ứng viên lần lượt là 0,1791 và 0,3144.

Chưa có điểm người nghe thật. Mở `.work/listener_study_final/listen.html` để nghe ba bài mẫu và chấm các bài đã xáo trộn từ 0 (không phù hợp) đến 3 (rất phù hợp). Dùng mã tự chọn, chấm đủ từng nhóm rồi tải CSV. Không chia sẻ `key.json` với người chấm. Chạy `python -X utf8 -B -m tv3.listener_study score --final --ratings <file1.csv> <file2.csv> --output listener_summary.json` để tổng hợp và lưu kết quả. Tệp đầu ra phải chưa tồn tại. Mã chỉ tổng hợp các cặp người nghe và truy vấn đã chấm đủ. NDCG tính trên tập ứng viên đã chấm, lượt có toàn điểm 0 nhận NDCG bằng 0. Khoảng tin cậy lấy mẫu lại truy vấn và chỉ phản ánh độ bất định theo truy vấn với nhóm người nghe hiện có.

### Cách tổ chức chấm

1. Xin người tham gia đồng ý trước, dùng mã như L01 và không thu tên hay thông tin liên hệ. Mỗi người mở biểu mẫu riêng và dùng một mã duy nhất.
2. Chia nhóm theo số trên biểu mẫu. Nếu có thể, mỗi nhóm nên được ít nhất 3 người chấm độc lập. Chấm thử 1–2 nhóm để thống nhất cách hiểu thang điểm trước khi bắt đầu.
3. Nghe ba bài mẫu, sau đó chấm mức phù hợp của từng bài với các mẫu. Nếu không nghe được một bài, bỏ qua nhóm đó và ghi lý do riêng. Chỉ xuất CSV của những nhóm đã chấm đủ.
4. Tổng hợp CSV, báo cáo số người, số nhóm và số lượt hoàn chỉnh. Ghi rõ nhóm nào chưa đủ người chấm và giới hạn của mẫu thuận tiện. Kết quả thí điểm không đại diện mọi người nghe.

## Tái lập

### Khả năng dùng đánh giá người nghe CPCD

Đã kiểm tra [CPCD của Google Research](https://github.com/google-research-datasets/cpcd) trên 467 hội thoại test. Ghép tên bài và nghệ sĩ với ID Zing duy nhất được 10 bài có đánh giá, tương ứng 23 cặp hội thoại và bài (15 thích, 8 không thích). Không có lượt đánh giá đã ghép nào có bài thích đã ghép ở lượt trước. Mẫu quá ít để xác nhận M8 trong luồng hiện tại. Đây là nguồn hội thoại tiếng Anh, không thay thế đánh giá người nghe nhạc Việt. Không đưa điểm CPCD vào huấn luyện hay tính điểm người nghe của dự án.

Chạy `python -X utf8 -B -m tv3.cpcd_overlap <duong-dan-cpcd-test.jsonl>` với tệp `data/cpcd_v1.dialogs.test.jsonl` từ kho CPCD. Dữ liệu gốc được cấp phép CC BY 4.0, ghi công Google Research và các tác giả trong bài CPCD.

### Xác nhận thêm bằng Apple Music

Từ trang Apple Music Vietnamese Music, nhóm cố định 35 playlist công khai. Có 33 playlist ghép được ít nhất 4 bài theo tên và tập nghệ sĩ với ZingMP3, qua lọc Jaccard 0,9 với các tập trước. Mỗi truy vấn dùng 3 bài mẫu, các bài còn lại làm nhãn đồng xuất hiện. Đây là mẫu biên tập có thiên lệch, chưa phải đánh giá người nghe.

| Mô hình | NDCG@10 | Recall@10 | Nghệ sĩ Top 10 |
| --- | ---: | ---: | ---: |
| M6 | 0,3636 | 0,3239 | 3,00 |
| M7 | 0,3434 | 0,2999 | 3,82 |
| M8 | 0,3113 | 0,2459 | 3,39 |

M7 trừ M6 đạt −0,0203, khoảng bootstrap 95% [−0,0419; −0,0009]. M8 trừ M7 đạt −0,0320, khoảng [−0,0744; 0,0057]. M8 có 2/33 lượt dự phòng do trùng ID, P95 20,29 giây. M7 tăng đa dạng nhưng có đánh đổi NDCG trên nguồn này. Không dùng tập này để chỉnh tham số.

Chạy `python -X utf8 -B -m tv3.apple_holdout score` để tổng hợp. Nguồn và tiêu chí chọn mẫu lưu tại `source/apple_holdout/`.

Biểu mẫu Apple Music đã tạo ở `.work/listener_study_apple/listen.html`. Sau khi người nghe xuất CSV, chạy `python -X utf8 -B -m tv3.listener_study score --apple --ratings <file1.csv> <file2.csv> --output listener_apple.json`. Dùng `--final` cho biểu mẫu NhacCuaTui. Không trộn CSV giữa hai biểu mẫu.

### Kiểm tra đánh đổi đa dạng trên TV2

Trên 80 playlist Validation chưa dùng trong các thí nghiệm TV3 đã lưu, nhóm cố định 20 phát triển, 20 validation và 40 giữ riêng. TV2 từng dùng nguồn Validation để chọn cấu hình. Ngưỡng đặt trước cho phép mất tối đa 0,005 NDCG@10 trên tập phát triển. Không cấu hình giới hạn lặp nghệ sĩ nào đạt ngưỡng, nên lựa chọn theo tiêu chí này là giữ thứ tự M6. Trên 40 playlist giữ riêng, M6 đạt 0,4122 và M7 đạt 0,4043. M7 tăng từ 5,50 lên 5,93 nghệ sĩ trong Top 10. Chênh lệch NDCG −0,0079, khoảng bootstrap 95% [−0,0218; 0,0046]. Người dùng có thể ưu tiên đa dạng để chọn M7. Kết quả không chứng minh M7 tăng relevance.

Manifest và kết quả từng playlist nằm ở `evaluation/diversity_study_manifest.json` và `evaluation/diversity_study.json`. Chạy lại bằng `python -X utf8 -B -m tv3.diversity_study run` trong thư mục làm việc riêng vì lệnh bảo vệ tệp kết quả hiện có.

### Thử kết hợp thứ hạng M7 và M8

Trên 27 playlist NhacCuaTui đã xem, thử 5 trọng số cho thứ hạng M8. Trọng số 0,5 có NDCG@10 cao nhất trong các trọng số thử, 0,1352. Trên 24 playlist TV2 giữ riêng chưa dùng cho các thí nghiệm TV3 đã lưu, M7 đạt 0,3946, M8 đạt 0,4276 và kết hợp đạt 0,4074. Chênh lệch kết hợp trừ M7 là 0,0128, khoảng bootstrap 95% [−0,0055; 0,0337]. Có 4/24 lượt M8 dùng dự phòng. Nguồn TV2 từng dùng để chọn cấu hình TV2. Kết quả chưa xác nhận lợi ích ổn định và không đo mức phù hợp do người nghe chấm.

Xem `evaluation/rank_blend_results.json`, `rank_blend_manifest.json` và `rank_blend_test.jsonl`. Giữ luồng chính hiện tại vì lợi ích chưa chắc chắn và chi phí gọi Qwen.

### Kiểm tra khi có yêu cầu nghệ sĩ

Trên 24 playlist TV2 giữ riêng khác, mô phỏng ưu tiên nghệ sĩ chính của bài mẫu đầu tiên. M7 và quy tắc ưu tiên nghệ sĩ cùng đạt NDCG@10 0,2933; M8 đạt 0,2930. Chênh lệch M8 trừ M7 là −0,0004, khoảng bootstrap 95% [−0,0391; 0,0330]. Có 1/24 lượt dự phòng. Phép thử không xác nhận lợi ích tăng thêm của Qwen trong tình huống này. Nguồn vẫn là Validation TV2. Xem `evaluation/artist_preference_summary.json` và manifest cùng tên.

Trên 33 playlist Apple Music đã xem, thử thêm cùng tình huống ưu tiên nghệ sĩ. M7 và quy tắc đạt 0,3511 NDCG@10, M8 đạt 0,3424. Chênh lệch −0,0088, khoảng bootstrap 95% [−0,0461; 0,0247], 2 lượt dự phòng. Đây là kiểm tra bổ sung trên nguồn đã dùng cho các phân tích trước, chưa phải xác nhận mù. Xem `evaluation/external_artist_summary.json`.

Chạy lặp cùng cấu hình Qwen trên 33 playlist này đạt 0,3331, với 3 lượt dự phòng. Chỉ 21/33 truy vấn có NDCG giống lần đầu. M7 không đổi. Chênh lệch giữa hai lần M8 là −0,0093, khoảng bootstrap 95% [−0,0410; 0,0171]. Kết quả phụ thuộc lần gọi mô hình dù đã đặt nhiệt độ 0 và seed 42. Xem `evaluation/external_artist_stability.json`; chạy `python -X utf8 -B -m tv3.rerank_stability` để so sánh hai bản lưu.

Các tệp nguồn, kế hoạch và kiểm tra ghép V3 nằm trong `source/nct_holdout_v3/`. Chạy `python -X utf8 -B -m tv3.nct_external_v3 score` để tổng hợp bản xếp hạng đã lưu. `python -X utf8 -B -m tv3.retrieval_audit` kiểm tra độ phủ ứng viên V3. `python -X utf8 -B -m tv3.m7_ablation --external-v3` kiểm tra thành phần trên tập V3. Không điều chỉnh mô hình dựa trên tập V3. Kết quả NLU và xếp hạng chi tiết nằm trong `evaluation/`. Muốn chạy lại Qwen trên tập đã khóa, giữ bản kết quả hiện có và chọn thư mục làm việc riêng.

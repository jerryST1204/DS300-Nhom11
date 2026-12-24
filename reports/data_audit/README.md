# Rà soát dữ liệu VieMuse

## Phạm vi
Kiểm tra bản V7 đang được Web và mô hình đọc, đối chiếu với tập Audio + Lyrics thử nghiệm. Giữ nguyên dữ liệu, checkpoint và Mood. Kết quả máy đọc được nằm trong [current.json](current.json). Chạy lại bằng `python -X utf8 -B -m scripts.audit_data_engineering`. Lệnh cập nhật riêng tệp kết quả kiểm tra.

## Độ phủ

| Thành phần | Số bài trong dữ liệu chính | Tỷ lệ |
|---|---:|---:|
| Danh mục ZingMP3 | 28.665 | 100% |
| Song Text và Summary | 28.665 mỗi loại | 100% |
| Lyrics Embedding | 14.594 | 50,91% |
| Audio Features | 4.880 | 17,02% |
| Có cả Audio và Lyrics | 3.646 | 12,72% |
| Genre | 25.680 | 89,59% |
| Release Year | 26.493 | 92,42% |

Tập thử nghiệm hợp nhất tại `.work/audio_lyrics_subset` có 12.728 bài đủ Audio và Lyrics. Tổng Audio sau hợp nhất checkpoint cục bộ là 22.267. Phần Audio bổ sung chưa được ghi vào dữ liệu chính. Việc dựng lại tập thử nghiệm cần các SQLite trong `.work/audio_eval_inputs`.

## Tính toàn vẹn và chia tập

Manifest SHA-256, ID của checkpoint ALS/Two-Tower và dữ liệu đầu vào đều đạt kiểm tra. Vector hữu hạn, đúng số hàng và chuẩn hóa. Không có playlist ID trùng giữa Train, Validation và Test. Độ tương đồng Jaccard lớn nhất giữa Test và Train là 0,875, giữa Validation và Train là 0,868. Không phát hiện cặp đạt 0,9. Điều này chưa loại trừ mọi bản thu trùng hoặc khác phiên bản.

Full có 3.285 playlist Train, 341 Validation và 158 Test. Trong 25.476 bài xuất hiện ở Train có 13.099 bài chỉ xuất hiện một lần. Test có 87/3.350 lượt tương tác với bài chưa xuất hiện ở Train. Playlist phản ánh đồng xuất hiện, không cung cấp lịch sử nghe cá nhân. K-core được tạo từ Train.

## Các điểm cần lưu ý

- Có 173 nhóm trùng tên và nghệ sĩ, gồm 353 bài. Cần kiểm tra phiên bản trước khi gộp.
- Thiếu 2 URL, 2.985 Genre, 2.172 Release Year và 3 Duration. Không tự điền bằng suy đoán.
- 28.587 nhãn tiếng Việt và 78 tiếng Anh. Có 27.357 nhãn tiếng Việt dựa trên tiêu đề hoặc vùng và còn mang tính tạm thời. Không dùng tỷ lệ này như bằng chứng ngôn ngữ lời đã được người nghe xác minh.
- Nguồn Audio bổ sung có bản thu và quy trình trích xuất cần kiểm chứng tính tương đương. Bốn SQLite qua integrity_check và không có ID Audio thành công trùng trong bước hợp nhất. Lỗi và bài không có bản thu vẫn còn trong checkpoint.
- Song Text được tạo từ tên bài và nghệ sĩ. Summary dùng metadata. Khóa lưu trữ `emotion` là tên cũ của Song Text, không biểu diễn nhãn cảm xúc đã xác thực.
- Mood hiện dùng dự đoán thử trên 12.728 bài có cả Audio và Lyrics. Kết quả mới tốt hơn Logistic Regression trên hai người chấm, nhưng tập chấm ưu tiên nhãn hiếm và chưa đại diện danh mục. Các bài ngoài tập này có thể dùng nhãn pilot cũ hoặc thiếu Mood.
- README và một số hướng dẫn cũ mô tả Audio 4.880 bài và không dùng Audio trong xếp hạng mặc định. Điều này đúng cho dữ liệu chính, còn thử nghiệm Audio + Lyrics có độ phủ riêng. Cần ghi rõ phiên bản khi báo cáo.

## Khuyến nghị

Giữ nguyên tập đánh giá và Mood hiện tại. Ưu tiên kiểm tra thủ công các nhóm trùng bản thu và nhãn ngôn ngữ tạm thời nếu có thời gian. Khi đưa Audio bổ sung vào luồng mặc định, cần đối chiếu nguồn, chuẩn hóa theo Train, cập nhật manifest và đánh giá lại các checkpoint liên quan.

# Thực nghiệm Audio Features và Mood

Chạy lại từ thư mục dự án bằng `python -m scripts.evaluate_audio_mood`.
Kết quả chi tiết nằm trong `content_audio.json` và `mood.json`.

## Khuyến nghị theo âm thanh

So sánh Content Cosine trên toàn danh mục ZingMP3, dùng 341 truy vấn validation.
Trọng số âm thanh được thử ở 0%, 10%, 20% và 30%. Phần còn lại giữ tỷ lệ
Song Text 45 : Summary 45 : Lyrics 10. Điểm được chuẩn hóa theo các đặc trưng
có sẵn cho từng ứng viên. Chỉ 184 truy vấn validation có ít nhất một bài mẫu
chứa Audio Features.

| Trọng số âm thanh | NDCG@10 | Recall@100 |
| --- | ---: | ---: |
| 0% | 0,3593 | 47,62% |
| 10% | 0,3395 | 44,38% |
| 20% | 0,3312 | 42,57% |
| 30% | 0,3294 | 41,69% |

Trên 158 truy vấn test đã từng được sử dụng, cấu hình 0% đạt NDCG@10
0,2959 và Recall@100 41,53%. Cấu hình 10% đạt 0,2733 và 37,88%.
Trọng số 10% là cấu hình có âm thanh tốt nhất trên validation.
Khoảng tin cậy bootstrap ghép cặp theo truy vấn có trong JSON.
Kết quả này ủng hộ giữ trọng số âm thanh bằng 0 cho cách trộn hiện tại.
Không thể suy rộng thành kết luận mọi cách sử dụng âm thanh đều kém.

## Dự đoán Mood

Nhãn thử nghiệm lấy từ tiêu đề playlist thuộc tập train. Nhãn phản ánh cách
đặt tên playlist và chưa được người nghe xác nhận. Trong 2.183 bài có nhãn,
362 bài có cả Audio Features và Lyrics. Chỉ hai lớp buồn và thư giãn đủ mẫu
cho thử nghiệm này, gồm 342 bài. Các lớp năng động, hoài niệm và vui có lần
lượt 12, 6 và 2 bài trong phần giao nên chưa đánh giá đáng tin cậy.

| Đầu vào | Balanced accuracy | Macro F1 |
| --- | ---: | ---: |
| Audio Features | 53,50% | 0,5263 |
| Lyrics | 59,43% | 0,5847 |
| Audio + Lyrics | 54,96% | 0,5374 |
| Dự đoán lớp đa số | 50,20% | 0,4763 |

Ba lượt kiểm thử chia theo playlist, loại khỏi tập huấn luyện các bài
trùng playlist hoặc nghệ sĩ với tập kiểm thử. Bộ chuẩn hóa âm thanh chỉ
được fit trên tập huấn luyện từng lượt. Sau khi loại trùng, mỗi lượt còn
41–47 bài huấn luyện và 114 bài kiểm thử. Các mô hình dùng hồi quy logistic
với trọng số lớp cân bằng. Kết quả gộp dự đoán ngoài tập huấn luyện.

Lyrics đạt điểm cao nhất trong thử nghiệm nhỏ này. Chưa có bằng chứng để
khẳng định mô hình nhận diện cảm xúc thực của người nghe hoặc hoạt động tốt
cho các nhãn khác. Nên thu nhãn Mood do người nghe chấm trước khi đưa vào
luồng chính.

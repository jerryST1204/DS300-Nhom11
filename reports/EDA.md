# V6 · Dữ liệu và phạm vi đánh giá

**Quy ước đánh giá chính.** Nhóm cố định 158 playlist test Full với 474 lượt bài đầu vào và 2.876 lượt đáp án. Chỉ dùng 341 truy vấn validation để chọn tham số. Kết quả test đo khả năng bổ sung bài cho playlist trong danh mục Zing đã chọn. Do cách chọn nguồn ban đầu có sử dụng thống kê tổng hợp, kết quả chưa cho biết hiệu quả trên một nguồn playlist độc lập hay lịch sử nghe cá nhân.

Danh mục có 30.633 bài, gồm 28.665 từ Zing và 1.968 từ Huấn. Nhãn gốc gồm 30.016 vi và 617 en. Tỷ lệ 90/10 chỉ áp dụng cho demo 6.170 bài, gồm 5.553 vi và 617 en theo nhãn gốc.

## Tương tác và chia tập

3.784 playlist biểu thị ngữ cảnh đồng xuất hiện. Không có lịch sử nghe cá nhân hoặc bằng chứng về thứ tự nghe. Mỗi playlist validation và test Full có ba bài đầu vào chọn bằng phép xáo trộn cố định theo mã playlist, các bài còn lại làm đáp án.

| Tập | Playlist train | Bài train | Cặp train | Truy vấn val | Truy vấn test | Lượt đích test |
|---|---:|---:|---:|---:|---:|---:|
| Full | 3.285 | 25.476 | 70.549 | 341 | 158 | 2.876 |
| Warm | 3.225 | 12.377 | 57.450 | 250 | 128 | 2.472 |
| K-core 2 | 3.119 | 12.311 | 57.280 | 249 | 128 | 2.470 |
| K-core 3 | 2.219 | 6.573 | 44.989 | 196 | 116 | 2.167 |
| K-core 5 | 1.384 | 2.862 | 30.724 | 140 | 94 | 1.722 |

Full có 13.099/25.476 bài train chỉ xuất hiện một lần (51,42%), vượt mục tiêu nội bộ 50%. Có 65/2.876 lượt đích test chưa xuất hiện trong train (2,26%). Tỷ lệ này chỉ phản ánh danh mục cố định.

Warm giữ bài có ít nhất hai playlist train. K-core lặp loại bài và playlist train có ít hơn k liên kết tới khi ổn định. Hai cách đều giữ nguyên số cột. Truy vấn sau khi lọc cần còn ít nhất một bài đầu vào và một đáp án. Cold-start bằng 0 trên những tập này do cách lọc. Điểm trên tập con cần đi kèm độ phủ.

## Giới hạn

Đã kiểm tra thêm 1.303 URL sitemap và 712 liên kết chủ đề. Không có truy vấn mới đủ điều kiện từ hai đợt đó. Full dùng holdout nội bộ trên danh mục đã có. Trong 158 playlist test, 155 đã xuất hiện ở bản dữ liệu trước. Nguồn cũ được ưu tiên theo thống kê tổng hợp. Việc tách playlist trong V6 giúp đánh giá nội bộ, chưa chứng minh khả năng tổng quát hóa sang nguồn độc lập.

## Ngôn ngữ và vector

Đợt rà đầu ưu tiên 600 bài ít tương tác có nhãn tạm. Đợt sau lấy 3.000 bài nhãn tạm khác theo thứ tự băm mã. Dấu tiếng Việt và từ tiếng Anh thường gặp hỗ trợ nhãn gốc của 2.184 bài. Có 1.414 bài thiếu bằng chứng và 2 bài có tín hiệu trái nhãn gốc. Cả 1.416 trường hợp được ghi unknown trong bảng rà tự động. Chưa có xác nhận thủ công cho toàn bộ mẫu.

Vector 1.024 chiều gồm emotion cho 30.633 bài, summary cho 2.193 bài và BGE-M3 từ phần lời công khai cho 2.186 bài (7,14%). Lời cần ít nhất 40 từ, dùng tối đa 6.000 ký tự. Chỉ lưu vector và tín hiệu tổng hợp. Xem [số liệu máy đọc được](stats.json).

## Kiểm tra test độc lập ngày 20/12/2026

Đối chiếu 100 sitemap playlist chính thức của Zing với 12.252 mã trong bản chụp trước. Trong 12.262 liên kết hiện tại có 23 mã mới. Đã đọc cả trang web và di động. Sau ánh xạ vào danh mục V6, 21 playlist khớp 0 bài, meChill khớp 1 và HepiHepi khớp 3. Không có playlist đủ 3 bài đầu vào và ít nhất 1 đáp án. Chưa thể đo cold-start hoặc độ đa dạng trên test độc lập. Giữ nguyên 158 truy vấn nội bộ.

Xem [kết quả từng playlist](../source/external/audit.jsonl). Chạy `python -B scripts/collection/external.py` để kiểm tra lại bản chụp. Thêm `--refresh` để kiểm tra mã mới so với bản chụp đã lưu. Kết quả tạm trong `.work/`. Mã được đối chiếu với bản chụp cũ và nguồn đã dùng. Kiểm tra Jaccard trên bài đã ánh xạ với cả ba tập và các playlist mới được giữ, loại từ 0,9. Chỉ dùng các trang công khai. Tập rỗng chưa đủ điều kiện đánh giá.

## Rà soát bổ sung trên V6

Chạy `python -B scripts/audit.py`. Thêm `--huan` khi máy có commit 6ec3503 của nhánh Huan để đối chiếu nguồn.

- **Emotion.** Có 30.463 vector phân biệt trên 30.633 bài. Trong 2.205 mã đối chiếu được với Huấn, 2.193 vector Summary khác 0 khớp bản gốc. Không vector Emotion nào trong mẫu khớp từng phần tử với bản gốc ở dung sai kiểm tra, dù cosine trung vị đạt 0,973. Chưa xác định được chính xác quy trình tạo Emotion V6. Mã nguồn Huấn dùng cả tiêu đề, nghệ sĩ, thể loại và phần cảm xúc nếu có.
- **Kiểm tra trên validation.** Với 176 playlist có cặp bài khác nghệ sĩ, chọn một cặp mỗi playlist bằng seed 42. Cosine Emotion trung bình đạt 0,5804 trong cùng playlist và 0,5635 khi ghép bài đầu với bài Zing ngoài playlist khác nghệ sĩ. Chênh lệch 0,0169 chỉ mô tả đồng xuất hiện, chưa xác nhận độ chính xác cảm xúc.
- **Âm thanh.** Đã tích hợp 28 đặc trưng tín hiệu từ SongFeatures.csv. Xem thống kê bên dưới.
- **Độ đa dạng.** 63/158 playlist test có tên bắt đầu bằng “Những Bài Hát Hay Nhất Của”. 2.876 lượt đích gồm 2.158 bài và 1.111 tên nghệ sĩ sau khi tách dấu phẩy, bỏ khoảng trắng, chuẩn hóa hoa thường và loại tên tập thể chung. Có 799 lượt đích trùng ít nhất một nghệ sĩ với đầu vào. 129/158 truy vấn thiếu vector lời ở cả ba bài đầu vào.
## Metadata sau đối chiếu

- Khôi phục 8.129/8.132 thời lượng theo mã Zing, gồm [2.307 từ playlist](review/duration_candidates.csv) và 5.822 từ trang bài hát. Còn ZW7WD60Z và Z8DU7BWO chuyển hướng về trang chủ, Z67OZ60D trả thời lượng bằng 0. Cả ba để trống thời lượng và hai liên kết hỏng đã được bỏ.
- Dựng 1.739 URL YouTube bằng ID video khớp tiêu đề và mã kênh trong Dataset/data/raw_metadata.csv của Huấn tại 6ec3503. Chưa kiểm tra khả năng phát từng video. 229 bản thu cục bộ không có URL xác thực.
- [38 bài thiếu nghệ sĩ](review/artist_review.csv) giữ trống tên. 36 gợi ý lấy từ matched_artist khi tên bài trùng sau chuẩn hóa trong tracks_with_lyrics_cleaned.csv của Huấn. Chưa xác minh người thể hiện bản thu.
- [173 nhóm cùng tên và nghệ sĩ](review/duplicate_review.csv) gồm 353 mã bài. 104 nhóm chênh tối đa 2 giây, 69 nhóm chênh nhiều hơn. Giữ từng ID vì thời lượng chưa xác định được hai bản ghi có cùng âm thanh hay không.

## Đặc trưng âm thanh

File có 7.965 dòng, 7.927 thành công và 38 lỗi. Đối chiếu mã trang chuẩn của Zing với danh mục và bảng bí danh. Giữ 4.880 bài (15,93%). Loại 3.027 bài ngoài danh mục, 11 mã chưa xác định được, 8 bản chênh thời lượng trên 3 giây và 1 bản khác tiêu đề. Xem [các dòng bị loại](review/audio_excluded.csv).

Dữ liệu 22.050 Hz gồm tempo, 12 chroma, 13 MFCC, spectral centroid và zero crossing rate. Ước lượng trung bình và độ lệch chuẩn trên 4.659 bài có audio và tương tác train Full. Chuẩn hóa từng cột, sau đó chuẩn hóa L2 từng hàng. Bài thiếu dùng mask False.

| Tập | Truy vấn có audio đầu vào | Lượt đầu vào có audio | Lượt đáp án có audio |
|---|---:|---:|---:|
| Validation | 184/341 | 312/1.023 | 2.785/7.349 |
| Test | 109/158 | 200/474 | 1.554/2.876 |

Dùng scripts/build.py để dựng lại từ source/audio.csv và data/processed/audio_ids.csv. Bản nguồn rút gọn chỉ giữ mã Zing, thông tin kỹ thuật và đặc trưng cho các bài khớp. Muốn nhập lại từ CSV gốc, chạy scripts/collection/resolve_audio.py rồi scripts/collection/import_audio.py với đường dẫn CSV làm đối số từ thư mục gốc, sau đó dựng và kiểm tra lại. Kết quả tra cứu trực tuyến có thể thay đổi.

## Metadata theo bài hát

Đã chuẩn hóa cách viết nghệ sĩ trên 2.748 dòng. Đợt thu ngày 20/12/2026 bao phủ 28.663 URL bài hát Zing, gồm 200 bài thử ban đầu. Thu theo mã bài, không sử dụng danh sách playlist hay đáp án test. Sau khi thử lại, 2.170 bài không trả về dữ liệu phù hợp. Trong 26.493 bài có năm công bố, 813 bài chỉ có nhãn khu vực hoặc quốc gia. Đã loại các nhãn này khỏi genre.

| Trường | Số bài trên 30.633 | Độ phủ |
|---|---:|---:|
| Thể loại hoặc chủ đề | 25.909 | 84,58% |
| Năm công bố | 26.493 | 86,49% |
| Có cả hai | 25.680 | 83,83% |

Thể loại gồm 25.680 bài từ Zing và 229 bài theo thư mục của Huấn. Các nhãn có thể gồm chủ đề như Tết. Năm lấy từ datePublished trong khoảng 2010–2026, chưa xác minh năm phát hành gốc. Giữ trống khi thiếu bằng chứng. Để dựng lại, chạy `python -B scripts/collection/metadata.py --apply` từ bản chụp `source/song_metadata.jsonl`, sau đó chạy build và validate.

Với phép kiểm tra Emotion trên 176 playlist validation, bootstrap 10.000 lần theo playlist cho khoảng 95% của chênh lệch cosine là [0,0087, 0,0250]. Khoảng này chỉ phản ánh mẫu cặp bài đã chọn, chưa xác minh cảm xúc bằng nhãn độc lập.

## Biểu đồ cho báo cáo

| Danh mục | Tương tác và đánh giá |
|---|---|
| [12 nhãn phổ biến](figures/genre.png) | [Độ dài playlist train](figures/length.png) |
| [Năm công bố](figures/year.png) | [Số lần xuất hiện](figures/frequency.png) |
| [20 tên nghệ sĩ](figures/artists.png) | [Đuôi dài](figures/long_tail.png) |
| [Độ phủ vector](figures/coverage.png) | [Số truy vấn sau lọc](figures/splits.png) |
| [Tempo](figures/tempo.png) | [Đáp án đã gặp và chưa gặp](figures/cold.png) |

V-Pop xuất hiện ở 13.808 bài, tiếp theo là Nhạc Trữ Tình (5.601) và Rap Việt (2.008). Một bài có thể thuộc nhiều nhóm. Tên nghệ sĩ là chuỗi ghi công từ nguồn, có thể bao gồm tên chương trình. Năm 2025 có nhiều bản ghi nhất (3.746). Trung vị tempo là 123,05 BPM trên 4.880 bài có âm thanh. Phân bố này chưa đại diện cho toàn danh mục.

Trung vị độ dài playlist train là 18 bài. 2.547 bài có tần suất cao nhất chiếm 43,00% tổng số cặp train. Khi báo cáo tác động của lọc dữ liệu, đặt độ phủ truy vấn cạnh điểm xếp hạng để tránh diễn giải sai khi các tập con dễ hơn.

## Mood thử nghiệm và kiểm tra Emotion

[Danh sách nhãn suy luận](review/mood_pilot.csv) chỉ sử dụng tiêu đề playlist train. Quy tắc từ khóa trong [mã phân tích](../scripts/eda.py) bỏ qua tiêu đề tuyển tập nghệ sĩ, tiêu đề khớp nhiều nhóm và 240 bài nhận nhãn mâu thuẫn. Kết quả có 2.183 bài gồm 1.044 thư giãn, 923 buồn, 140 năng động, 57 hoài niệm và 19 vui. Nhóm lãng mạn chưa có ví dụ đủ điều kiện. Mỗi dòng lưu mã playlist làm bằng chứng. Nhãn phản ánh cách biên tập playlist và có thể sai ở cấp bài hát.

Chỉ 353 bài được ít nhất hai playlist ủng hộ cùng nhãn. Với từng bài trong nhóm này, lấy cosine Emotion trung bình với các bài cùng nhãn trừ trung bình với các bài khác nhãn. Loại cặp trùng nghệ sĩ hoặc chung playlist cung cấp nhãn. Chênh lệch trung bình là +0,0072 ở 148 bài buồn và +0,0014 ở 205 bài thư giãn. Hai mức chênh nhỏ và chỉ có hai nhóm đủ mẫu. Chưa đủ bằng chứng để dùng Emotion như bộ phân loại cảm xúc. Cần người nghe đánh giá độc lập trước khi dùng nhãn này làm chuẩn. Không đưa Mood vào tập test hoặc dùng làm đáp án cho mô hình.

Chạy `python -B scripts/eda.py` để tái tạo hình và bảng Mood. Phần báo cáo tiếng Việt nằm trong [data_acl.tex](data_acl.tex). Các giới hạn về nguồn và thiết kế đánh giá được trình bày ngay trong phần này.

# Phần trình bày khuyến nghị · Khoảng 4 phút

Bốn phần dưới đây dành cho 4 slide trong bộ 10–15 slide chung. Có thể đưa hình so sánh hai tập vào phần dự phòng khi thời lượng ngắn.

## 1. Từ 3 bài đầu vào, hệ thống tìm lại các bài còn thiếu · 45 giây

**Ý chính trên slide**

- Mỗi playlist cung cấp 3 bài. Hệ thống gợi ý tối đa 100 bài khác.
- Nhóm chia 3.784 playlist thành 3.285 để học, 341 để chọn tham số và 158 để đánh giá cuối.
- Recall@100 đo tỷ lệ bài bị ẩn mà hệ thống tìm lại được, tính trung bình theo playlist.

**Lời trình bày**
“Nhóm em đánh giá tầng khuyến nghị bằng cách giữ lại ba bài trong một playlist rồi yêu cầu hệ thống tìm lại những bài còn lại. Mỗi phương pháp nhận cùng đầu vào và được chấm trên cùng các playlist Full. Riêng hai mô hình lọc cộng tác học trên Warm để khai thác những bài có ít nhất hai tương tác Train. Khi mô hình không gợi ý được bài nào, nhóm vẫn giữ truy vấn và cho điểm 0.”

![So sánh hai tập](figures/splits.svg)

## 2. RRF kết hợp bốn danh sách gợi ý · 60 giây

**Ý chính trên slide**

- M0 xếp bài theo độ phổ biến để làm mốc so sánh.
- M1 Item-KNN và M2 ALS học từ Warm Train. M3 Content Cosine và M4 Two-Tower dùng đặc trưng nội dung.
- M5 RRF cộng điểm theo thứ hạng của M1–M4. M6 MMR xếp lại 100 bài để hạn chế các gợi ý quá giống nhau.

**Lời trình bày**
“Item-KNN tìm các bài thường đi cùng nhau, còn ALS học vector từ tương tác. Content Cosine so sánh đặc trưng có sẵn. Two-Tower học cách biểu diễn nhóm bài đầu vào và bài ứng viên từ các cặp Train. Khi thử bỏ từng đặc trưng trên Validation, M3 đạt Recall@100 cao nhất khi bỏ Audio. Chúng em giữ ba thành phần còn lại. RRF gộp thứ hạng nên các mô hình không cần có cùng thang điểm.”

![Thử bỏ đặc trưng](figures/features.svg)

## 3. RRF tìm lại 58,98% số bài bị ẩn trên Full Test · 75 giây

**Ý chính trên slide**

- M5 đạt Recall@100 cao hơn M4, mô hình đơn lẻ tốt nhất, 18,34 điểm phần trăm.
- M4 phủ 36,54% danh mục, cao hơn mức 30,35% của M5.

**Lời trình bày**
“Trước khi xem điểm Test, nhóm đã khóa cấu hình theo Validation. Trên 158 truy vấn Test, trung bình mỗi playlist, RRF tìm lại gần 59% số bài bị ẩn trong 100 gợi ý đầu. M4 là mô hình đơn lẻ có Recall@100 cao nhất với 40,64%. Tuy nhiên, M4 giới thiệu 11.193 bài khác nhau, nhiều hơn 9.296 bài của RRF. Vì vậy kết hợp giúp tăng khả năng tìm lại đáp án nhưng không dẫn đầu về độ phủ danh mục.”

![Recall trên Test](figures/test.svg)

## 4. Sau MMR, thêm 3 playlist có bài đúng trong Top 10 · 60 giây

**Ý chính trên slide**

- Trên Validation, λ = 0,90 giữ NDCG@10 cao nhất trong các cấu hình tăng độ đa dạng.
- Trên Test, 118/158 playlist có bài đúng trong Top 10, so với 115/158 trước MMR. ILD@10 tăng từ 0,3609 lên 0,3641.
- ILD đo khác biệt giữa các vector Emotion. Cần phản hồi từ người nghe để đánh giá trải nghiệm thực tế.

**Lời trình bày**
“Biểu đồ thể hiện việc chọn λ trên Validation. Khi giảm λ, các bài đầu khác nhau hơn theo vector Emotion, nhưng thứ hạng bài đúng có thể giảm. Nhóm chọn 0,90 để giữ NDCG cao nhất trong các cấu hình tăng đa dạng. Trên Test, số playlist có bài đúng trong Top 10 tăng thêm ba. Đây là thay đổi nhỏ quan sát được trên tập nội bộ. Hệ thống chưa được đánh giá bằng ý kiến người nghe hay dữ liệu độc lập.”

![Đánh đổi khi chọn lambda trên Validation](figures/mmr.svg)

## Chuyển sang demo của hội thoại

“Với ba bài nhóm vừa chọn, tầng khuyến nghị trả về danh sách đã xếp hạng. Mời các bạn xem cách giao diện hội thoại hiển thị tên bài, nghệ sĩ và liên kết nghe.”

## Câu hỏi vấn đáp

**Hai trường mới của dữ liệu có làm thay đổi kết quả đã báo cáo không?**
Không. Thể loại và năm công bố giúp hội thoại mô tả bài hát. Các mô hình đã khóa không dùng hai trường này để tính điểm. Năm công bố trên Zing có thể khác năm phát hành đầu tiên.

**Vì sao 76 truy vấn rỗng nhưng Warm Validation chỉ giữ 250 trong 341 truy vấn?**
Mô hình có thể tạo gợi ý khi còn seed thuộc Warm. Để giữ một truy vấn trong tập con Warm, truy vấn còn phải có ít nhất một đáp án thuộc Warm. Có 265 truy vấn còn seed, trong đó 15 truy vấn không còn đáp án thuộc Warm.

**Vì sao không chọn mô hình bằng Test?**
Nếu chọn tham số sau khi xem Test, điểm cuối sẽ chịu ảnh hưởng của quyết định dựa trên chính tập dùng để đánh giá. Nhóm chọn bằng Validation và lưu cấu hình trước khi chấm.

**Tại sao M1 và M2 có thể trả về rỗng?**
Chỉ 12.377 bài có tương tác Warm. Nếu cả ba seed đều ngoài Warm thì hai mô hình thiếu tín hiệu. Trên Validation có 76 truy vấn như vậy. M5 vẫn dùng được M3 và M4.

**Vì sao Warm Test có 128 truy vấn mà bảng lại ghi 158?**
128 là số truy vấn còn cả seed lẫn đích sau khi lọc Warm. Bảng dùng 158 truy vấn Full để so sánh công bằng. Warm giữ 2.472/2.876 lượt đích.

**Tại sao Recall@100 bằng nhau sau MMR?**
MMR chỉ đổi thứ tự trong 100 bài. Tập bài không đổi, nhưng 10 bài đầu có thể thay đổi.

**Có thể kết luận Audio không hữu ích không?**
Không. Kết quả chỉ áp dụng cho cách kết hợp trọng số bằng nhau và độ phủ Audio hiện tại. Tương tự, việc bỏ Emotion làm giảm điểm còn chịu ảnh hưởng bởi độ phủ 100% của đặc trưng này.

**Vì sao M1, M2 đạt điểm Test cao hơn Validation?**
Tỷ lệ lượt đích chưa từng gặp trong Full Train khác nhau, 21,76% ở Validation so với 2,26% ở Test. Đây là một yếu tố có thể góp phần vào khác biệt. Chưa có bằng chứng về quan hệ nhân quả.

**Phân biệt độ phủ và ILD thế nào?**
Độ phủ đếm số bài khác nhau được đề xuất trên toàn tập. ILD đo mức khác nhau giữa các bài trong cùng danh sách Top 10. Một hệ thống có thể phủ nhiều bài nhưng mỗi danh sách riêng lại rất giống nhau.

**Vì sao M6 đo được nhanh hơn M5 dù có thêm bước xử lý?**
Thời gian đo dao động theo tải máy. Một lần đo không đủ để khẳng định M6 nhanh hơn. Các số liệu không gồm thời gian nạp mô hình, giao diện hoặc xử lý hội thoại.

**Có dùng lịch sử nghe riêng của người dùng không?**
Dữ liệu là playlist. Hệ thống học từ sự đồng xuất hiện và đặc trưng bài hát. Ngữ cảnh truy vấn đến từ các bài đầu vào.

**Vì sao dùng Genre và năm công bố ở M4 trong bản thử nghiệm?**

Trên Validation, M3 giảm điểm khi cho hai trường mới trọng số ngang các nhóm vector nội dung. M4 học cách kết hợp các trường này với Emotion. Khi chỉ thay M4, M6 tìm lại trung bình 59,68% số bài đích, so với 58,79% trước đó. Số playlist trúng Top 10 tăng từ 273 lên 279, còn độ phủ giảm 0,69 điểm phần trăm. Đây là thử nghiệm sau khi chấm Test. Điểm Test 58,98% thuộc cấu hình gốc.

**Mô hình mới có tốt hơn cho mọi playlist không?**

Trên 341 playlist Validation, Recall@100 tăng ở 83, bằng nhau ở 223 và giảm ở 35. Ở Top 10, 18 playlist chuyển từ trượt sang trúng và 12 chuyển từ trúng sang trượt. Trong 1.599 lượt đích chưa gặp ở Full Train, Top 100 tìm lại thêm 22 lượt.

**Vì sao giữ cả bốn nguồn khi M1 có điểm riêng thấp?**

Với M4 mới, bỏ M1 giúp NDCG@10 tăng từ 0,3959 lên 0,4257 nhưng Recall@100 giảm 1,21 điểm phần trăm. Bỏ M3 làm giảm nhiều nhất, 5,35 điểm. Mục tiêu chính là tìm đủ ứng viên.

**Năm công bố hay Genre hữu ích hơn?**

Trong M4, thêm riêng năm đạt 47,79%, Genre đạt 46,99%, cả hai đạt 47,75%. Khoảng cách 0,04 điểm phần trăm chưa đủ để kết luận chỉ dùng năm tốt hơn một cách ổn định.

**Nếu cả ba bài chưa có trong Train thì sao?**

Trong 24 truy vấn như vậy, M1 và M2 không trả bài. M3 và M4 vẫn dùng được nội dung. M6 với M4 mới đạt 83,00% Recall@100 trên nhóm nhỏ này. [Bảng đầy đủ](../results/studies/README.md).

**Mức tăng 0,89 điểm phần trăm đã đủ để khẳng định bản mới tốt hơn chưa?**

Chưa. Kiểm định đổi dấu theo playlist cho p khoảng 0,031 nhưng khoảng bootstrap 95% vẫn chứa 0. Cả hai dùng lại Validation đã chọn cấu hình. Cần dữ liệu độc lập để xác nhận. Các con số này chỉ so sánh Recall@100 của hai bản M6.

[Biểu đồ M4](figures/m4_ablation.svg) · [Bỏ từng nguồn Hybrid](figures/hybrid_ablation.svg) · [Cold-start](figures/cold_start.svg)

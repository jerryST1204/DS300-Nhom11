# Phần trình bày TV2 · Khoảng 4 phút

Bốn phần dưới đây dành cho 4 slide trong bộ 10–15 slide chung. Có thể đưa hình so sánh hai tập vào phần dự phòng khi thời lượng ngắn.

## 1. Bài toán và dữ liệu · 45 giây

**Ý chính trên slide**
3 bài đầu vào → tối đa 100 ứng viên · 3.285 playlist Train · 341 Validation · 158 Test.

**Lời trình bày**
“Nhóm em đánh giá tầng khuyến nghị bằng cách giữ lại ba bài trong một playlist rồi yêu cầu hệ thống tìm lại những bài còn lại. Mỗi phương pháp nhận cùng đầu vào và được chấm trên cùng các playlist Full. Riêng hai mô hình lọc cộng tác học trên Warm để khai thác những bài có ít nhất hai tương tác Train. Khi mô hình không gợi ý được bài nào, nhóm vẫn giữ truy vấn và cho điểm 0.”

![So sánh hai tập](figures/splits.svg)

## 2. Từ từng phương pháp đến mô hình kết hợp · 60 giây

**Ý chính trên slide**
M0 làm mốc. M1–M2 học từ đồng xuất hiện. M3–M4 dùng nội dung. M5 gộp bốn danh sách. M6 xếp lại 100 bài.

**Lời trình bày**
“Item-KNN tìm các bài thường đi cùng nhau, còn ALS học vector từ tương tác. Content Cosine so sánh đặc trưng có sẵn. Two-Tower học cách biểu diễn nhóm bài đầu vào và bài ứng viên từ các cặp Train. Khi thử bỏ từng đặc trưng trên Validation, M3 đạt Recall@100 cao nhất khi bỏ Audio. Chúng em giữ ba thành phần còn lại. RRF gộp thứ hạng nên các mô hình không cần có cùng thang điểm.”

![Thử bỏ đặc trưng](figures/features.svg)

## 3. Kết quả chính · 75 giây

**Ý chính trên slide**
Recall@100 của M5 đạt 58,98%, cao hơn M4 khoảng 18,34 điểm phần trăm. M4 có độ phủ cao nhất.

**Lời trình bày**
“Trước khi xem điểm Test, nhóm đã khóa cấu hình theo Validation. Trên 158 truy vấn Test, trung bình mỗi playlist, RRF tìm lại gần 59% số bài bị ẩn trong 100 gợi ý đầu. M4 là mô hình đơn lẻ có Recall@100 cao nhất với 40,64%. Tuy nhiên, M4 giới thiệu 11.193 bài khác nhau, nhiều hơn 9.296 bài của RRF. Vì vậy kết hợp giúp tăng khả năng tìm lại đáp án nhưng không dẫn đầu về độ phủ danh mục.”

![Recall trên Test](figures/test.svg)

## 4. Độ đa dạng và giới hạn · 60 giây

**Ý chính trên slide**
λ = 0,90 · Test có 115 → 118 truy vấn tìm đúng ít nhất một bài ở Top 10 · ILD@10 từ 0,3609 lên 0,3641.

**Lời trình bày**
“Biểu đồ thể hiện việc chọn λ trên Validation. Khi giảm λ, các bài đầu khác nhau hơn theo vector Emotion, nhưng thứ hạng bài đúng có thể giảm. Nhóm chọn 0,90 để giữ NDCG cao nhất trong các cấu hình tăng đa dạng. Trên Test, số playlist có bài đúng trong Top 10 tăng thêm ba. Đây là thay đổi nhỏ quan sát được trên tập nội bộ. Hệ thống chưa được đánh giá bằng ý kiến người nghe hay dữ liệu độc lập.”

![Đánh đổi khi chọn lambda trên Validation](figures/mmr.svg)

## Câu hỏi vấn đáp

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

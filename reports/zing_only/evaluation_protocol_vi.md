# Quy trình đánh giá hệ khuyến nghị nhạc Việt

Đây là thiết kế đề xuất cho DS300. Các cỡ mẫu hội thoại và người nghe bên dưới là mục tiêu thí điểm của nhóm. Chưa có điểm chấm người nghe.

## 1. Gợi ý từ bài mẫu

Dùng 341 playlist Validation để chọn tham số. Trên 158 playlist Test, mỗi playlist cung cấp ba bài mẫu ngẫu nhiên cố định. Các bài còn lại là đáp án. Xếp hạng trên toàn danh mục 28.665 bài sau khi loại bài mẫu. Kiểm tra trùng ID và playlist gần trùng giữa các tập, chỉ dùng Train để học tham số và tính độ phổ biến. Ghi lại phiên bản dữ liệu và cấu hình. Test đã xem nhiều lần nên công bố đây là kết quả thăm dò. Nếu thu thêm playlist, khóa tập mới trước khi điều chỉnh.

So sánh Most Popular, Item-KNN, Implicit ALS, Content Cosine, Two-Tower, Reciprocal Rank Fusion và Maximal Marginal Relevance trên cùng truy vấn. Báo cáo Recall@100 cho tập ứng viên và NDCG@10, Recall@10 cho danh sách hiển thị. Tính trung bình theo playlist. Recall@K là tỷ lệ bài ẩn tìm lại trong K kết quả. NDCG@10 thưởng nhiều hơn cho bài đúng ở vị trí cao. MMR chỉ đổi thứ tự trong 100 bài nên Recall@100 giữ nguyên. Đo thêm số nghệ sĩ chính khác nhau trong Top 10 và tỷ lệ danh mục xuất hiện trong Top 10 toàn bộ truy vấn.

Thử một bài mẫu bằng từng bài trong ba bài gốc, vẫn loại cả ba để giữ đáp án chung. Lấy trung bình ba lượt trong từng playlist. Với bài chưa xuất hiện trong Train, báo cáo riêng Recall@100 trên các mục tiêu đó và số playlist có mục tiêu hợp lệ. So sánh cặp bằng bootstrap 10.000 lần theo playlist, báo khoảng 95%. Không diễn giải đồng xuất hiện là lịch sử nghe.

## 2. Hội thoại trên web

Khóa trước 30 phiên mới, mỗi phiên 2–4 lượt. Chia đều sáu nhóm gồm tìm tên/nghệ sĩ, lọc nhiều điều kiện, gợi ý theo bài mẫu, tâm trạng/ngữ cảnh, tìm chủ đề lời và phản hồi nhiều lượt. Người viết ca kiểm thử ghi trước ý định, điều kiện, số lượng, trạng thái mong đợi và trường hợp cần hỏi lại. Tách theo kịch bản, tránh dùng lại câu đã sửa lỗi. Chạy qua cùng hàm trả lời của web, lưu đầu vào, trạng thái, ID hiển thị và thời gian. Đối chiếu trực tiếp metadata với nhãn viết tay độc lập, tránh dùng lại hàm lọc của hệ thống làm đáp án.

| Tính năng | Ví dụ | Cách chấm |
|---|---|---|
| Tìm bài | Bước Qua Nhau của Vũ. | Xác nhận ID đúng trước khi chạy, đo Hit@1 và MRR trên danh sách tìm kiếm. Với nhiều bản hợp lệ, chấp nhận tập ID đã ghi trước |
| Điều kiện bắt buộc | 5 bài Việt sau 2020, tránh rap | Tỷ lệ bài vi phạm trên tổng bài trả về, tỷ lệ lượt đủ số lượng trên lượt có đủ ứng viên. Thiếu metadata bắt buộc tính là chưa xác minh |
| Giữ ngữ cảnh | Thêm 3 bài, đừng trùng | Số phiên giữ đúng điều kiện và không lặp trên tổng phiên yêu cầu, kiểm tra từng lượt |
| Tâm trạng | Nhạc buồn rap | Kiểm tra Rap bằng metadata và chấm mức buồn bằng người nghe |
| Chủ đề lời | Nhạc về tình yêu đơn phương | Người chấm đối chiếu nội dung lời qua nguồn được phép. Không suy ra khớp nguyên câu từ cosine |
| Thiếu dữ kiện | Tôi nhớ một câu hát | Kiểm tra hỏi lại đúng khi thiếu câu. Tách trường hợp thiếu văn bản gốc và lỗi dịch vụ embedding |

Đo tỷ lệ phiên đạt toàn bộ yêu cầu, tỷ lệ trả rỗng ngoài dự kiến, P50/P95 theo nhóm. Tách lượt khởi động, ghi cấu hình máy và trạng thái dịch vụ. Kiểm tra dữ liệu không rò giữa hai phiên. Lượt rỗng không được tự tính là thỏa bộ lọc. Tách kiểm thử chức năng khỏi đánh giá cảm nhận.

## 3. Người nghe và Audio Features

Thí điểm 12 yêu cầu gồm 4 tâm trạng, 4 ngữ cảnh và 4 chủ đề lời. Dùng 3 người chấm độc lập nếu có thể, ghi rõ nếu là thành viên nhóm. Chọn 5 bài đầu của mỗi phương án cho từng câu. Gộp theo ID trong mỗi câu, ẩn tên phương án, đảo thứ tự. Mỗi người chấm 0 nếu không phù hợp, 1 nếu phù hợp một phần, 2 nếu phù hợp rõ. Cho phép bỏ qua khi thiếu bằng chứng, ghi tỷ lệ chưa chấm. Chỉ so sánh các câu được chấm đủ cho cả hai phương án. Tính điểm trung bình từng bài rồi từng câu, báo trung bình theo câu và số câu thắng, hòa, thua. Nếu dùng NDCG@5, lấy thứ tự lý tưởng trong tập bài đã gộp và chấm, báo riêng câu toàn điểm 0. Chấm thêm cả danh sách về độ đa dạng và mức hài lòng, 1–5.

Web hiện chưa dùng Audio để xếp hạng. So sánh mặc định với bản thử nghiệm có Audio trên cùng yêu cầu, điều kiện và danh mục khi có bản thử nghiệm. Báo tỷ lệ bài có Audio trong kết quả và giữ cả ca thiếu Audio. Với truy vấn không có bài mẫu, thay trọng số Content Cosine không tác động tới nhánh tìm trực tiếp từ danh mục. Muốn đánh giá Audio cho tâm trạng cần tạo phương án dùng dự báo tâm trạng từ Audio ngay tại nhánh đó. Không dùng nhãn playlist đang phục vụ xếp hạng để tự xác nhận chất lượng. Balanced Accuracy và Macro-F1 chỉ dùng cho phân loại tâm trạng riêng.

## Tài liệu tham khảo

- [Bendada và cộng sự, SIGIR 2023, Automatic Playlist Continuation](https://www.lamsade.dauphine.fr/~cazenave/papers/Sigir2023.pdf)
- [Conversational Playlist Curation Dataset, SIGIR 2023](https://arxiv.org/pdf/2303.06791)
- [Evaluating conversational recommender systems](https://link.springer.com/article/10.1007/s10462-022-10229-x)
- [Garg và cộng sự, 2026, bản arXiv](https://arxiv.org/pdf/2608.23484)

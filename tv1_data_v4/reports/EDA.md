# Dataset V4 · Kết quả tăng độ phủ

Danh mục cố định theo V2 gồm 30,633 bài. Bổ sung 1,797 playlist Zing công khai, chia theo mã playlist vào train/val/test, chỉ giữ bài đã có trong danh mục. Playlist nguồn có ít nhất 5 bài, cho phép giữ 3 bài khớp danh mục trong bản chiếu. Các truy vấn chính cần ít nhất 4 bài. Không tạo lượt nghe giả. Vẫn giữ nguyên 200 playlist validation và 200 playlist test của V2, cùng các bài đầu vào và đích.

| Chỉ số | V2 | V4 |
|---|---:|---:|
| Playlist | 2002 | 3799 |
| Cặp playlist–bài | 59596 | 90071 |
| Bài chỉ xuất hiện một lần / bài có tương tác | 18803/28665 (65,6%) | 13735/28665 (47.92%) |
| Lượt đích chưa có trong train trên test V2 | 1850/5054 (36,6%) | 1429/5054 (28.27%) |

Mục tiêu dưới 40% và dưới 30% tương ứng. Kết quả chưa đạt đủ hai mục tiêu trên phạm vi danh mục cố định.

## Phạm vi và giới hạn

So với V3 (14.451/28.665 = 50,41%), V4 cho phép giữ playlist nguồn có ít nhất 3 bài khớp danh mục. Việc này bổ sung cặp có thật từ các playlist trước đây bị loại.

Đã đọc 7757 playlist bổ sung, trong đó 1797 được giữ. Có 87046 ID khác ngoài danh mục V2. Các ID này được lưu trong bản thu thập và không tính vào chỉ số danh mục cố định. Có {'under_3_catalog_tracks': 4720, 'under_5_source_tracks': 1222, 'near_duplicate': 18} playlist bị loại. Bỏ playlist gần trùng khi Jaccard từ 0,9 trên danh mục cố định với playlist đã giữ. Playlist bổ sung được chia bằng hàm băm ID, 80% train, 10% validation, 10% test. Test mới bổ sung còn 44/2394 lượt đích chưa có trong train. Toàn bộ test gồm 1473/7448 lượt chưa có trong train. Bản thu thập và thứ tự nguồn ở thư mục nguồn v3 của workspace.

Đây là đánh giá trên danh mục cố định và test kế thừa V2. Hàng đợi thu thập ban đầu ưu tiên nghệ sĩ dựa trên tần suất tổng hợp của V2, có bao gồm val/test. Vì vậy kết quả mang tính chẩn đoán, chưa phải phép đánh giá độc lập hoàn toàn. Cần tập test mới thu độc lập nếu dùng để kết luận khả năng tổng quát hóa. Playlist biên tập là ngữ cảnh đồng xuất hiện, không phải lịch sử nghe cá nhân. Nhãn ngôn ngữ và vector kế thừa V2 vẫn có giới hạn như báo cáo V2.

## Tập Warm cho lọc cộng tác

Chọn bài có ít nhất 2 playlist trong train V4, giữ nguyên các cột ID. Có 12336 bài, tỷ lệ singleton và cold trên tập được chiếu đều bằng 0 theo cách chọn. Trong 7448 lượt đích test Full, 4752 lượt còn dùng được trong truy vấn có đầu vào Warm. Các lượt còn lại không được tính vào điểm Warm. Khi báo cáo cần ghi độ phủ này và đánh giá Full riêng. Dữ liệu tại data/splits/warm.

## Dữ liệu cho TV2

Dùng Full làm thí nghiệm chính. K-core chỉ tính từ train, xem bảng bên dưới. Độ phủ truy vấn giảm khi lọc. Recall tham chiếu dùng cùng tập validation Full và cho truy vấn không tính được điểm 0.

| Tập | Bài train | Cặp train | Truy vấn test dùng được | Recall@100 validation |
|---|---:|---:|---:|---:|
| Full | 25454 | 72784 | 367 | 30.9277% |
| 2 | 12307 | 59592 | 278 | 23.5715% |
| 3 | 6841 | 48066 | 230 | 18.3958% |
| 5 | 3019 | 33342 | 176 | 13.2829% |

K-core được chọn theo validation là k=2. Xem data/splits để dùng ma trận và truy vấn.

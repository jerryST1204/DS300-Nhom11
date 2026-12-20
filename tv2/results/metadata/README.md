# Genre và năm công bố trên Full Validation

Thử nghiệm bổ sung sau khi đã xem kết quả Test V6. Dữ liệu TV1 ở `27a0b04`. Cả 341 truy vấn Validation dùng cùng quy tắc lọc và cùng 30.633 ứng viên. Chưa có kết quả trên dữ liệu độc lập cho bản này.

## Chạy thử

Từ thư mục gốc, dùng môi trường Python đã cài thư viện của nhóm.

```python
from tv2.recommender import MusicRecommender

model = MusicRecommender(metadata_variant="m4")
for row in model.suggest(["ZZ909ZEI", "Z69FIDW9", "Z6708WAZ"], top_k=5):
    print(row["rank"], row["title"], row["artist"])
```

Tham số chọn nơi dùng cả hai trường mới. Giá trị `"m4"` chỉ đổi M4, `"m3"` chỉ đổi M3, `"both"` đổi cả hai. Đầu ra luôn là M6. Bỏ tham số để dùng cấu hình gốc đã chấm Test.

## Kết quả

| Mô hình và nơi thêm dữ liệu | Recall@100 | NDCG@10 | HR@10 | Độ phủ@100 |
|---|---:|---:|---:|---:|
| M3 gốc | 45,57% | 0,3310 | 56,89% | 45,67% |
| M3 thêm Genre | 34,18% | 0,2809 | 54,84% | 46,14% |
| M3 thêm năm | 18,96% | 0,1846 | 40,76% | 41,37% |
| M3 thêm cả hai | 21,04% | 0,1841 | 39,30% | 44,57% |
| M4 gốc | 45,11% | 0,3289 | 60,41% | 60,30% |
| M4 thêm cả hai | 47,75% | 0,3702 | 68,62% | 58,53% |
| M5 gốc | 58,79% | 0,3871 | 79,47% | 53,70% |
| M5 dùng M4 mới | 59,68% | 0,3959 | 81,52% | 53,00% |
| M6 gốc | 58,79% | 0,3867 | 80,06% | 53,70% |
| M6 chỉ đổi M3 | 54,53% | 0,3146 | 75,07% | 52,19% |
| M6 chỉ đổi M4 | **59,68%** | **0,3933** | **81,82%** | 53,00% |
| M6 đổi cả M3 và M4 | 53,21% | 0,3105 | 76,83% | 51,83% |

Trong các bản M6, chỉ đổi M4 cho Recall@100 cao nhất. Số playlist trúng ít nhất một bài ở Top 10 tăng từ 273 lên 279. Độ phủ giảm khoảng 0,69 điểm phần trăm. ILD@10 tăng từ 0,3421 lên 0,3509. M5 dùng M4 mới có NDCG@10 nhỉnh hơn M6 tương ứng. Xem [kiểm định theo cặp cho Recall@100 của M6](../studies/README.md).

## So sánh từng playlist trên Validation

So cùng 341 playlist, giữ nguyên M3 và chỉ thay M4 trong M6. Recall@100 tăng ở 83 playlist, giữ nguyên ở 223 và giảm ở 35. Với Top 10, 18 playlist chuyển từ trượt sang trúng và 12 chuyển từ trúng sang trượt, nên tăng ròng 6 playlist.

Trong 1.599 lượt đáp án thuộc các bài chưa xuất hiện trong Full Train, bản gốc tìm lại 1.039 lượt và bản mới tìm lại 1.061 lượt ở Top 100. Đây là số lượt bài, khác với Recall@100 trung bình theo playlist. Kết quả chưa cho biết tác động riêng của Genre và năm đối với M4. Ở cùng vòng 5, M4 gốc đạt 45,11% và M4 mới đạt 46,06%. Vòng 15 là giới hạn đã thử.

Chạy `python -X utf8 -B -m unittest tv2.tests.integration -v` để kiểm tra lại các số đếm. Bản demo dùng trọng số đặt cạnh tệp này. Các lần huấn luyện mới trong `exports/metadata/` không tự thay thế trọng số bàn giao.

## Cách dùng dữ liệu TV1

- Genre gồm 35 nhãn thể loại hoặc chủ đề trên 25.909 bài. Mỗi nhãn có một cột. Tách theo dấu `|`, bỏ trùng và chuẩn hóa độ dài vector về 1 khi có nhãn.
- Năm công bố trên Zing có ở 26.493 bài. Dùng một cột cho mỗi năm từ 2010 đến 2026. Hai năm khác nhau không được tính là trùng. Năm công bố chưa xác nhận thời điểm phát hành gốc.
- M3 lấy trung bình cosine từng thành phần có dữ liệu ở cả hai phía. Bỏ qua ô trống. Với cách chia đều này, cùng năm có thể đóng góp ngang cả một nhóm vector nội dung. Kết quả của M3 chỉ áp dụng cho cách mã hóa và kết hợp đã thử.
- M4 ghép Emotion đã chuẩn hóa với hai nhóm cột mới thành 1.076 chiều, giữ các cột thiếu bằng 0 rồi chuẩn hóa từng bài. Học lại hai tháp trên Full Train với quy trình cũ. Vòng 15 đạt Recall@100 cao nhất trong giới hạn 15 vòng. M4 gốc chọn vòng 5. Xem [thử nghiệm riêng từng trường](../studies/README.md).
- M1, M2, hằng số RRF 60 và λ của MMR 0,90 giữ nguyên. MMR vẫn đo độ đa dạng bằng Emotion. Mood chỉ phục vụ phân tích theo TV1.

Chạy `python -X utf8 -B -m tv2.metadata_validation` để kiểm tra dữ liệu, học lại M4 và so sánh các cấu hình. Mỗi lần chạy ghi vào thư mục riêng trong `exports/metadata/`. [Kết quả đầy đủ](validation.json) và [trọng số M4 đã nén](m4_metadata.npz) được lưu riêng với hồ sơ Test.

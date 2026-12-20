# TV2 · Tầng khuyến nghị

Để xem kết quả cuối cùng, mở **[Báo cáo Test](results/test/TEST.md)**.
Để hiểu cách nhóm chọn tham số, xem **[Báo cáo Validation](results/validation/VALIDATION.md)**.

## Bàn giao

- **TV3** dùng [hướng dẫn tích hợp](docs/handoff_tv3.md) và [MusicRecommender](recommender.py). Nạp một lần, sau đó gọi `model.recommend(seed_ids, top_k=10)`.
- **Báo cáo ACL** ghép [phần TV2](docs/report_tv2.tex) bằng `\input{tv2/docs/report_tv2}` nếu tài liệu chính đặt tại gốc dự án. Thêm nội dung [tv2.bib](docs/tv2.bib) vào thư mục tài liệu tham khảo của nhóm và đưa tệp vào danh sách BibTeX hiện có. Dùng mẫu hỗ trợ tiếng Việt và `\citep`. Nếu dùng Overleaf, có thể tải hai tệp lên cùng thư mục với bài chính và đổi đường dẫn tương ứng. Kiểm tra giới hạn 9 trang nội dung chính sau khi ghép.
- **Seminar** có [lời trình bày và vấn đáp](docs/seminar.md) cùng [4 biểu đồ SVG](docs/figures/). Chạy `python -B tv2/docs/figures.py` để tạo lại hình từ JSON.

## Tìm file theo công việc

| Bạn muốn làm gì? | Mở ở đâu? |
|---|---|
| Xem cách chạy từng mô hình trên Validation | [run_experiment.py](run_experiment.py) |
| Xem cách loại bài trùng, loại seed và tính điểm | [evaluator.py](evaluator.py) |
| Xem cách khóa tham số và chấm Test | [final_eval.py](final_eval.py) |
| Xem số liệu từng cấu hình thử nghiệm | [results/validation/](results/validation/) |
| Lấy kết quả chính thức cho báo cáo | [results/test/full_test.json](results/test/full_test.json) |
| Kiểm tra chương trình bằng ví dụ nhỏ | [tests/](tests/) |

## Các mô hình theo thứ tự thực hiện

| Mã | File trong models/ | Công việc |
|---|---|---|
| M0 | [popularity.py](models/popularity.py) | Xếp bài theo số playlist Full Train chứa bài. |
| M1 | [item_knn.py](models/item_knn.py) | Tìm bài thường xuất hiện cùng các bài đầu vào trên Warm Train. |
| M2 | [als.py](models/als.py) | Học vector bài hát từ Warm Train và suy ra vector playlist từ seed. |
| M3 | [content_cosine.py](models/content_cosine.py) | So sánh các đặc trưng nội dung khả dụng. |
| M4 | [two_tower.py](models/two_tower.py) | Học cách ghép nhóm seed với bài ứng viên từ Full Train. |
| M5 | [hybrid_rrf.py](models/hybrid_rrf.py) | Gộp thứ hạng của M1 đến M4. |
| M6 | [mmr.py](models/mmr.py) | Xếp lại Top 100 của M5 để giảm trùng lặp nội dung. |

## Lệnh PowerShell

Chạy từ thư mục gốc dự án sau khi kích hoạt môi trường Python. Lệnh sau chạy kiểm thử, không chấm lại Test.

```powershell
python -B -m unittest discover -s tv2 -v
```

Kiểm tra dữ liệu, hồ sơ gốc và chạy thử gợi ý từ ba bài trong danh sách demo.

```powershell
python -B scripts/validate.py
python -B -m tv2.verify
python -B -m tv2.recommender
```

Để chạy lại một mô hình trên Validation, thay `m1` bằng mã tương ứng. Kiểm tra dữ liệu trước khi học. Kết quả mới có dấu thời gian trong `exports/validation/` ở gốc dự án. Các bảng trong `results/` giữ nguyên số liệu đã dùng khi khóa cấu hình.

```powershell
python -B -m tv2.run_experiment --model m1
```

M5 và M6 dùng cấu hình Validation gốc cùng trọng số M4 trong `results/test/`. Không cần thư mục `exports/` khi clone. Nếu chạy M4 riêng, trọng số mới lưu trong `exports/` và không thay đổi đầu vào M5, M6 hay demo.

## Hồ sơ Test đã khóa

[results/test/](results/test/) chứa cấu hình, mã kiểm tra SHA-256, trọng số M4 và kết quả chính thức. Không cần chạy lại Test.

Tệp [source.zip](results/test/source.zip) lưu nguyên các tệp được liệt kê trong mục `sha256` của [cấu hình gốc](results/test/frozen_config.json), theo đường dẫn trước khi sắp xếp. Đối chiếu mã kiểm tra với các tệp trong ZIP. Mã đang dùng nằm trong `tv2/` và `tv2/models/`.

Trọng số đã khóa nằm tại [results/test/frozen_m4.npz](results/test/frozen_m4.npz). Chương trình tự chuyển đường dẫn cũ trong cấu hình sang vị trí này khi nạp mô hình.

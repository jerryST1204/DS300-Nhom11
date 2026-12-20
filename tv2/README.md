# TV2 · Tầng khuyến nghị

Để xem kết quả cuối cùng, mở **[Báo cáo Test](results/test/TEST.md)**.
Để hiểu cách nhóm chọn tham số, xem **[Báo cáo Validation](results/validation/VALIDATION.md)**.

## Bàn giao

Gói bàn giao hiện tại là `TV2-V6-kiem-chung.zip`, dùng cùng dữ liệu TV1 `27a0b04`. Khi trình bày điểm Test, chạy bản mặc định. Mở [hướng dẫn TV3](docs/handoff_tv3.md) để kiểm tra phiên bản đang dùng.

**Bốn nâng cấp TV2.** Dùng `python -X utf8 -B -m tv2.recommender --explain` để xem lý do từng bài. [Báo cáo Validation bổ sung](results/studies/README.md) so sánh đặc trưng M4, đóng góp từng nguồn Hybrid và khả năng gợi ý theo số bài đầu vào chưa gặp.

**Thử nghiệm bổ sung trên Validation.** Để dùng hai trường mới trong mô hình, gọi `MusicRecommender(metadata_variant="m4")`. Bản này giữ M3 gốc và đưa cả Genre lẫn năm công bố vào M4 trước khi kết hợp M5–M6. [Kết quả và cách chạy](results/metadata/README.md). Lệnh `MusicRecommender()` vẫn tái hiện cấu hình Test chính thức.

Đã đối chiếu bản TV1 `27a0b04` với dữ liệu gốc `419148d`. Danh mục có 25.909 bài có nhãn thể loại hoặc chủ đề và 26.493 bài có năm công bố. Dùng `model.metadata(track_id)` để lấy thông tin hiển thị. Các mô hình đã khóa không sử dụng hai trường này. Mood là thử nghiệm phân tích của TV1.

Khi ghép [phần dữ liệu TV1](../reports/data_acl.tex) với phần TV2, cần phân biệt **Warm Train** dùng để học M1–M2 với **Warm Validation/Test** chỉ để báo cáo độ phủ. Tất cả phương pháp được chấm trên Full.

Đề xuất thay câu về Warm và k-core trong báo cáo chung bằng đoạn sau.

> M1 và M2 học trên Warm Train. Nhóm đánh giá tất cả mô hình trên Full Validation và Full Test, đồng thời báo cáo tỷ lệ truy vấn và bài đích còn lại sau khi lọc Warm. Tập k-core chỉ dùng cho phân tích bổ sung.

- **TV3** dùng [hướng dẫn tích hợp](docs/handoff_tv3.md) và [MusicRecommender](recommender.py). Nạp một lần rồi gọi `model.suggest(seed_ids, top_k=10)` để hiển thị hoặc `model.recommend(seed_ids)` để lấy tối đa 100 ứng viên.
- **Báo cáo ACL** ghép [phần TV2](docs/report_tv2.tex) bằng `\input{tv2/docs/report_tv2}` nếu tài liệu chính đặt tại gốc dự án. Thêm nội dung [tv2.bib](docs/tv2.bib) vào thư mục tài liệu tham khảo của nhóm và đưa tệp vào danh sách BibTeX hiện có. Dùng mẫu hỗ trợ tiếng Việt và `\citep`. Nếu dùng Overleaf, có thể tải hai tệp lên cùng thư mục với bài chính và đổi đường dẫn tương ứng. Kiểm tra giới hạn 9 trang nội dung chính sau khi ghép.
- **Seminar** có [lời trình bày và vấn đáp](docs/seminar.md) cùng [7 biểu đồ SVG](docs/figures/). Chạy `python -B tv2/docs/figures.py` để tạo lại hình từ JSON.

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

TV2 dùng Python 3.12 x64. Nếu tạo môi trường mới trên Windows, chạy từ thư mục gốc dự án. Bỏ qua bước này khi đã có môi trường tương thích.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r tv2/requirements-tested.txt
python -m pip check
```

Lệnh sau chạy kiểm thử, không chấm lại Test.

```powershell
python -B -m unittest discover -s tv2 -v
```

Để so sánh hai bản M6 bằng mô hình thật, chạy lệnh sau. Lệnh nạp lần lượt hai bản, kiểm tra demo, chạy trên toàn bộ 341 truy vấn Validation rồi đối chiếu điểm và số playlist thay đổi. Tách riêng vì bước này lâu hơn kiểm thử thông thường.

```powershell
python -X utf8 -B -m unittest tv2.tests.integration -v
```

Kiểm tra dữ liệu, hồ sơ gốc và chạy thử gợi ý từ ba bài trong danh sách demo.

```powershell
python -B scripts/validate.py
python -B -m tv2.verify
python -X utf8 -B -m tv2.recommender
```

Để chạy lại một mô hình trên Validation, thay `m1` bằng mã tương ứng. Kiểm tra dữ liệu trước khi học. Kết quả mới có dấu thời gian trong `exports/validation/` ở gốc dự án. Các bảng trong `results/` giữ nguyên số liệu đã dùng khi khóa cấu hình.

```powershell
python -B -m tv2.run_experiment --model m1
```

Trong kết quả mới, `data_commit` chỉ phiên bản TV1 tương ứng với danh sách tệp dữ liệu, còn `manifest_sha256` là mã kiểm tra của danh sách này. Chương trình kiểm tra nội dung từng tệp trước khi chạy.

Mục `runtime` ghi thời điểm, Python, hệ điều hành, các thư viện TV2, mã Git và SHA-256 các tệp nguồn dùng để chạy. `working_tree_dirty` cho biết có thay đổi cục bộ ở TV2, bộ đọc hoặc bộ kiểm tra dữ liệu. Khi chạy ZIP ngoài Git, hai trường Git có giá trị `null`. Kết quả M4 có mã kiểm tra trọng số vừa học, M5 và M6 ghi mã trọng số M4 đã dùng. Các báo cáo cũ được giữ nguyên.

[requirements-tested.txt](requirements-tested.txt) ghi các phiên bản đã dùng để kiểm tra TV2 trên Windows x64, Python 3.12.16. Có thể cài bằng `python -m pip install -r tv2/requirements-tested.txt` trong môi trường riêng. Các phần khác của nhóm dùng `requirements.txt` ở thư mục gốc.

M5 và M6 dùng cấu hình Validation gốc cùng trọng số M4 trong `results/test/`. Không cần thư mục `exports/` khi clone. Nếu chạy M4 riêng, trọng số mới lưu trong `exports/` và không thay đổi đầu vào M5, M6 hay demo.

## Hồ sơ Test đã khóa

M1 hiện cộng điểm theo thứ tự cột cố định. Bản đã khóa vẫn nằm trong kho lưu Test. [Hồ sơ kiểm chứng Validation](results/studies/recheck.json) và [mã đã chạy](results/studies/source.zip) lưu riêng lần đối chiếu sau sửa. `python -B -m tv2.recheck` học lại M1 và M2, đối chiếu với bản nạp sẵn, kiểm tra hai trọng số M4, tái hiện thí nghiệm và tính thống kê. Kết quả ghi vào `exports/recheck/`. Không sửa mã kiểm tra của thí nghiệm cũ.

Demo nạp [M1 và M2 đã tính sẵn](results/precomputed/) sau khi đối chiếu dữ liệu, cấu hình, mã và SHA-256. Kiểm tra `model.precomputed`. Nếu tệp thiếu hoặc không khớp, demo dựng lại từ Warm Train. Để tạo lại bản nạp sẵn trên máy, chạy `python -B -m tv2.precompute`. Lệnh này ghi lại hai tệp trong `tv2/results/precomputed/`. Huấn luyện và đánh giá thông thường vẫn dựng mô hình từ dữ liệu.

[results/test/](results/test/) chứa cấu hình, mã kiểm tra SHA-256, trọng số M4 và kết quả chính thức. Không cần chạy lại Test.

Tệp [source.zip](results/test/source.zip) lưu nguyên các tệp được liệt kê trong mục `sha256` của [cấu hình gốc](results/test/frozen_config.json), theo đường dẫn trước khi sắp xếp. Đối chiếu mã kiểm tra với các tệp trong ZIP. Mã đang dùng nằm trong `tv2/` và `tv2/models/`.

Trọng số đã khóa nằm tại [results/test/frozen_m4.npz](results/test/frozen_m4.npz). Chương trình tự chuyển đường dẫn cũ trong cấu hình sang vị trí này khi nạp mô hình.

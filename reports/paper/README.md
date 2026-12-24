# Báo cáo VieMuse

`main.tex` là bản thảo ACL tiếng Việt, `main.pdf` là bản biên dịch. Nội dung được tách thành `background.tex`, `methods.tex`, `experimental_sections.tex`, `analysis_details.tex` và `conclusion.tex`. Tài liệu tham khảo nằm trong `references.bib`.

Từ thư mục gốc, chạy `python -B -X utf8 -m scripts.figures_12k` để tạo lại biểu đồ từ kết quả đã lưu. Trong `reports/paper`, chạy `tectonic -X compile main.tex` hoặc dùng XeLaTeX và BibTeX. Trên Overleaf chọn XeLaTeX.

Kết quả hiện tại thuộc VieMuse 12k trong `reports/experiment_12k/`. Kiểm tra playlist gần trùng và so sánh V7 nằm trong `reports/final_12k/` và `reports/experiment_12k/v7_comparison.json`. Kết quả 160 playlist mới cùng nền tảng nằm trong `reports/final_12k/fresh/scores_extended.json`. Điểm nghe phù hợp theo truy vấn chưa được thu thập. Phiếu chấm nằm trong `reports/final_12k/listening_study/`.

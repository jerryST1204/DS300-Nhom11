# Gemma 3:4B so với M7

Chạy ngày 21/12/2026 trên CPU qua Ollama, context 4096, nhiệt độ 0. Mỗi truy vấn dùng cùng 20 ứng viên đã lưu và 3 bài mẫu. M7 lọc và đa dạng nghệ sĩ theo quy tắc hiện tại. M8 dùng Gemma xếp hạng, quay về M7 khi đầu ra không hợp lệ.

| Nguồn | Mô hình | NDCG@10 | Recall@10 | Nghệ sĩ Top 10 |
| --- | --- | ---: | ---: | ---: |
| NhacCuaTui (27) | M7 | 0,1334 | 0,1307 | 5,19 |
| NhacCuaTui (27) | Gemma M8 | 0,1195 | 0,1121 | 4,93 |
| Apple Music (33) | M7 | 0,3434 | 0,2999 | 3,79 |
| Apple Music (33) | Gemma M8 | 0,3610 | 0,3237 | 2,97 |

NDCG chênh lệch M8 trừ M7 trên NhacCuaTui là −0,0139, khoảng bootstrap ghép cặp 95% [−0,0432; 0,0016]. Trên Apple Music là +0,0177, khoảng [−0,0004; 0,0376]. Cả hai khoảng chứa 0. Gemma trả ID trùng ở 4/27 và 4/33 lượt. P95 riêng bước xếp hạng lần lượt 30,0 và 30,6 giây. Chưa đo độ trễ M7 trong phép thử này.

Nhãn là bài đồng xuất hiện trong playlist, chưa phải điểm hài lòng của người nghe. Hai nguồn có cách chọn mẫu khác nhau và đã được xem trong nghiên cứu trước. Giữ M7 mặc định, Gemma là tùy chọn thử nghiệm.

Tái lập với Ollama có `gemma3:4b` bằng `python -X utf8 -B -m tv3.gemma_compare nct_v3` và `python -X utf8 -B -m tv3.gemma_compare apple_final`. Các tệp `evaluation/gemma_*.jsonl` lưu từng lượt và `*_summary.json` lưu tổng hợp. Dùng `--score-only` để tổng hợp mà không gọi model.

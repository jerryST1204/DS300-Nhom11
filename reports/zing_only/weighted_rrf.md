# Weighted Reciprocal Rank Fusion

Giữ trọng số đều cho bốn nguồn. Cấu hình A tăng NDCG@10 trung bình 0,00785 nhưng giảm Recall@100 2,33 điểm phần trăm. Cả bốn khoảng tin cậy đều chứa 0.

341 truy vấn Validation, cùng danh sách Top 100 từ từng nguồn, RRF k=60, MMR λ=0,9, Lyrics 10%. Baseline khớp từng truy vấn lần thực nghiệm trên ba chỉ số xếp hạng. Chưa chấm lại Test.

Trọng số (%) theo thứ tự Item-KNN, Implicit ALS, Content Cosine, Two-Tower.

| Cấu hình | Trọng số | NDCG@10 | Recall@10 | Recall@100 | Coverage@100 | Khoảng 95% cho Δ NDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 25/25/25/25 | 0.38660 | 25.78% | 59.77% | 55.81% | [+0.00000, +0.00000] |
| A | 15/20/30/35 | 0.39445 | 27.63% | 57.44% | 59.32% | [-0.00990, +0.02580] |
| B | 10/20/35/35 | 0.39250 | 27.76% | 56.10% | 58.36% | [-0.01369, +0.02580] |
| C | 20/30/20/30 | 0.38548 | 25.57% | 59.26% | 56.36% | [-0.00538, +0.00292] |
| D | 15/15/35/35 | 0.39189 | 27.72% | 56.04% | 58.63% | [-0.01457, +0.02508] |

Bootstrap ghép cặp theo playlist, 10.000 lần với seed 42. Δ tính so với Baseline. Tệp weighted_rrf_val.json lưu điểm từng truy vấn và khoảng 98,75% sau hiệu chỉnh Bonferroni cho bốn so sánh. Chạy lại bằng python -m scripts.weighted_rrf_val sau lần thực nghiệm.
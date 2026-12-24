# Ablation Study

341 truy vấn Validation ZingMP3. RRF k=60, MMR λ=0,9, Lyrics 10%. P95 đo truy xuất, hợp nhất, xếp lại và lọc Top 100 trên máy cục bộ, một lượt sau khởi động, thứ tự xen kẽ, BLAS một luồng. Không gồm NLU hoặc giao diện. Coverage tính trên 28.665 bài.

| Cấu hình | NDCG@10 | Recall@10 | Recall@100 | Coverage@100 | P95 ms | Khoảng 95% cho Δ NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full Hybrid | 0.38660 | 25.78% | 59.77% | 55.81% | 38.01 | [+0.00000, +0.00000] |
| Without Item-KNN | 0.39395 | 27.90% | 57.98% | 56.32% | 37.55 | [-0.01116, +0.02592] |
| Without ALS | 0.38941 | 27.46% | 56.42% | 59.02% | 34.25 | [-0.01575, +0.02187] |
| Without Content | 0.30684 | 17.22% | 54.77% | 55.57% | 12.54 | [-0.10339, -0.05663] |
| Without Two-Tower | 0.33223 | 19.40% | 57.81% | 50.42% | 32.68 | [-0.07775, -0.03021] |
| Collaborative Only | 0.15955 | 7.91% | 23.73% | 31.75% | 7.25 | [-0.26989, -0.18390] |
| Content Only | 0.37613 | 27.41% | 49.31% | 58.54% | 33.07 | [-0.03527, +0.01506] |

Δ so với Full Hybrid, bootstrap ghép cặp 10.000 lần theo truy vấn, seed 42, chưa hiệu chỉnh nhiều so sánh. Content Only gồm Content Cosine và Two-Tower học từ playlist. Collaborative Only gồm Item-KNN và Implicit ALS. Mọi cấu hình vẫn dùng Song Text Embedding cho MMR.

Bỏ Item-KNN cho NDCG@10 cao nhất nhưng giảm Recall@100. Bỏ Content Cosine làm giảm NDCG@10 nhiều nhất. Giữ bốn nguồn làm mốc cho lần thực nghiệm. Chạy lại bằng python -m scripts.ablation_val từ thư mục gốc.
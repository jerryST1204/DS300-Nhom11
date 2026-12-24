# Kết quả thực nghiệm VieMuse 12.728 bài

## Thiết lập

Danh mục chính gồm 12.728 bài có Audio và Lyrics. Train có 2.702 playlist và 42.050 lượt bài. Giữ cách chia playlist ban đầu. Trong 341 truy vấn Validation và 158 truy vấn Test gốc, có 76 và 53 truy vấn có toàn bộ bài mẫu trong danh mục và ít nhất một đáp án trong danh mục. Chỉ chấm đáp án thuộc danh mục. Test đã được khảo sát trước đây.

## Xếp hạng

Kết quả trung bình trên 53 truy vấn Test. Coverage tính trên 12.728 bài.

| Phương pháp | NDCG@10 | Recall@100 | Coverage@100 |
|---|---:|---:|---:|
| Most Popular | 0,0723 | 14,34% | 0,80% |
| Item-KNN | 0,4016 | 51,68% | 19,80% |
| Implicit ALS | 0,4170 | 55,14% | 18,93% |
| Content Cosine | 0,2020 | 34,19% | 20,95% |
| Two-Tower | 0,2697 | 38,36% | 27,36% |
| RRF | 0,4523 | 63,23% | 24,12% |
| RRF + MMR | 0,4536 | 63,23% | 24,12% |

Xem ranking.json để lấy thêm Recall@10, Hit@10, ILD@10 và kết quả theo mức độ xuất hiện trong Train. Nhóm không xuất hiện trong Train có Recall@100 32% trên 5 truy vấn có đáp án thuộc nhóm. Cỡ mẫu nhỏ hạn chế kết luận.

## Đối chứng

ablation.json so sánh một và ba bài mẫu, cùng tập đích và loại ba bài mẫu khỏi kết quả. Trên 76 truy vấn Validation, NDCG@10 với ba bài mẫu đạt 0,3255 khi bỏ Audio và Lyrics, 0,3253 khi thêm Lyrics 5%, 0,3314 khi thêm Audio 5%, và 0,3329 khi thêm cả hai. Đây là đối chứng nhánh Content Cosine, Two-Tower vẫn dùng 80/10/10 trong mọi cấu hình.

## Hội thoại

web.json chứa 6 kịch bản, 8 lượt kiểm tra trên Web và thử nghiệm Mood nhãn yếu riêng biệt. Các lượt yêu cầu rõ trả về kết quả đúng điều kiện kiểm tra. Lượt thiếu câu hát yêu cầu làm rõ. Kết quả Mood trong file là thử nghiệm phân loại riêng, không đo mức hài lòng của người nghe.

external/ chứa phép thử bộ lọc đa dạng nghệ sĩ trên 7 truy vấn NhacCuaTui và 11 truy vấn Apple còn đáp ứng điều kiện danh mục. NDCG@10 lần lượt thay đổi từ 0,2993 xuống 0,2949 và từ 0,3979 xuống 0,3576. Đây là nguồn đối sánh bên ngoài, cỡ mẫu nhỏ.

## Giới hạn

Playlist biểu diễn sự đồng xuất hiện. Kết quả không xác nhận sở thích cá nhân hoặc mức phù hợp do người nghe chấm. Chưa có bộ truy vấn ngữ nghĩa mới được chấm độc lập. Chưa cập nhật LaTeX hoặc slide theo lần chạy này.

## Chạy lại

Chạy scripts.run_plan_12k, scripts.ablate_plan_12k, scripts.evaluate_web_use_cases và scripts.evaluate_zing_conversation từ thư mục gốc. Đổi đường dẫn đầu ra trước khi chạy lại để giữ kết quả cũ.

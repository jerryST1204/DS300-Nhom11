# Nguồn dữ liệu V6

Bản chụp đầu vào để dựng các tập chia là `data/processed/playlists.jsonl`. Mỗi dòng lưu mã, URL, ngày thu, nhóm, tập chia và danh sách bài đã ánh xạ. Dữ liệu nguồn bổ sung nằm trong collected.jsonl và train_extra.jsonl. Hai tệp lyrics_plan.json và lyrics_extended.json lưu mã bài được rà.

Với sitemap playlist chính thức của Zing, bỏ mã thuộc 2.002 playlist ban đầu. Giữ các mã mà SHA-256 của chuỗi ds300-holdout-1:ID chuyển sang số nguyên chia hết cho 10. Danh sách khóa trong holdout/plan.json. Đã đọc 1.000 URL, giữ 634 playlist qua bước lọc thể loại và độ dài nguồn, sau đó còn 158 truy vấn đủ điều kiện. test_done.json lưu mã đã đọc, test.jsonl lưu bản thu trước ánh xạ.

Ánh xạ theo aliases.csv và danh mục cố định. Dành riêng mã yêu cầu lẫn mã sau chuyển hướng, bỏ trùng mã và Jaccard từ 0,9 trên các tập bài đã ánh xạ. Ưu tiên test rồi validation rồi train. Validation kế thừa các hàng đủ điều kiện. Train dùng nguồn có ít nhất 5 bài, cho phép còn 2 bài sau ánh xạ. Validation và test cần ít nhất 4 bài khớp danh mục.

Các công cụ collect.py và review_lyrics.py trong scripts/collection dùng cho đợt thu mới, phụ thuộc nội dung web tại thời điểm chạy. Tạo vector mới cần Ollama với bge-m3 cục bộ. Dựng lại ma trận từ bản chụp bằng scripts/build.py không cần truy cập mạng.

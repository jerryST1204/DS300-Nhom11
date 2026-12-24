# Thực nghiệm Zing-only v7

Song Text Embedding (khóa lưu trữ emotion) và Metadata Summary phủ 28.665 bài. scripts.refresh_song_text đã thay 236 vector có mô tả nguồn cũ. Cấu hình hiện tại dùng trọng số 45%, 45%, 10% với 3.186 vector Lyrics. Các số liệu trong thư mục này đã được tính lại. Chạy python -m scripts.check_song_text_mood để tạo mood.json từ nhãn yếu train.

Danh mục đang dùng tại `data/` gồm 28.665 bài ZingMP3. 1.968 dòng nguồn Huấn đã được loại khỏi danh mục, ánh xạ và vector đang dùng. 237 dòng Zing từng có mã Huấn được giữ theo nguồn Zing và bỏ mã liên kết Huấn. Bản V6 trước chuyển đổi nằm trong `.work/v6_data_backup` và không được ứng dụng đọc.

Các playlist nội bộ không chứa bài Huấn trước khi lọc. Giữ nguyên phân chia theo playlist gồm 3.285 train, 341 validation và 158 test. Các tham số từ V6 được giữ cố định, Two-Tower và ALS được huấn luyện lại. Test đã được xem trước đây nên đây là đánh giá lặp trên cùng nguồn.

`test.json` và `val.json` chứa chỉ số xếp hạng. `config.json` ghi cấu hình và dấu kiểm tra dữ liệu. `two_tower.npz` và `als.npz` là trọng số mới. `nhaccuatui.json` và `apple.json` chứa kết quả lọc hội thoại, các truy vấn, thứ hạng và khoảng bootstrap ghép cặp. Các mẫu bên ngoài chỉ dùng bài ghép được với Zing, vẫn chịu thiên lệch chọn nguồn.

Từ thư mục gốc chạy `python -m scripts.validate_zing_only` để kiểm tra tính toàn vẹn. Để huấn luyện lại, chuyển thư mục kết quả hiện tại sang vị trí lưu trữ trước khi chạy `python -m scripts.evaluate_zing_only`. Sau đó chạy `python -m scripts.evaluate_zing_conversation`. Bộ hội thoại offline được chạy bằng `python -m assistant.evaluate zing_v7_replay` với LLM tắt.

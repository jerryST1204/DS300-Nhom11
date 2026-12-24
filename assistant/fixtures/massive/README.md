# MASSIVE tiếng Việt

`vi_test.json` trích các câu thuộc `scenario=music` hoặc `intent=play_music` trong tập `test` của MASSIVE 1.0. Nguồn [Amazon MASSIVE](https://github.com/alexa/massive), [bản dữ liệu gốc](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz), giấy phép CC BY 4.0 trong `LICENSE`. Các trường được giữ gồm ID, phân vùng, intent, scenario, câu và chú thích slot. Văn bản giữ nguyên Unicode nguồn.

`vi_dev_play_music.json` chứa các câu `play_music` thuộc phân vùng `dev` cùng nguồn. Chạy `python -X utf8 -B -m experiments.dialogue.massive_check --partition dev` để kiểm tra riêng.

`vi_train_play_music.json` chứa 639 câu `play_music` thuộc phân vùng train. Chạy cùng lệnh với `--partition train` để xem lỗi và precision/recall theo nhãn thể loại. Một số nhãn trong nguồn ghi thể loại dưới dạng `music_descriptor` hoặc tên playlist, nên các nhãn âm tính có thể chứa từ chỉ thể loại.

FitzGerald và cộng sự, *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages*, ACL 2023. Mã `experiments.dialogue.massive_check` chỉ chấm trích xuất thể loại trên các nhãn có ánh xạ định trước. Những thể loại ngoài danh mục ánh xạ được loại và số mẫu dương được báo riêng. Kết quả này không đo độ đúng hội thoại hay mức phù hợp bài hát. Một số lỗi đã được dùng để sửa quy tắc, do đó đây là kiểm tra chẩn đoán sau sửa.

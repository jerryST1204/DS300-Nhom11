# Hội thoại và hoàn thiện khuyến nghị

`nlu.py` phân tích câu bằng quy tắc. `seeds.py` đối chiếu bài mẫu và điều kiện với danh mục. `conversation.py` lưu trạng thái trong phiên. `catalog_retrieval.py` lọc và ưu tiên ứng viên. `engine.py` điều phối luồng chính.

Chạy Web bằng `python -X utf8 -B -m music_conversation.lab --open`.

Các mô-đun thử nghiệm LLM và tìm kiếm ngữ nghĩa được giữ để đối chiếu nghiên cứu cũ. Web và luồng khuyến nghị chính không sử dụng chúng. Kết quả đã lưu ở `results/`.

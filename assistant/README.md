# Hội thoại và Web Local

`engine.py` kết nối hiểu yêu cầu tiếng Việt, tìm ứng viên và lọc theo trạng thái phiên. `conversation.py` quản lý phiên, `nlu.py` nhận diện điều kiện. `lab.py` và `lab.html` cung cấp giao diện chạy cục bộ.

```python
from assistant.engine import MusicEngine

engine = MusicEngine()
session = engine.session()
reply = engine.reply(session, "Bước Qua Nhau của Vũ.", generate=None)
```

Luồng mặc định dùng quy tắc. Các cấu hình LLM và tìm kiếm ngữ nghĩa là thử nghiệm tùy chọn. Kết quả và giới hạn nằm trong `results/`.

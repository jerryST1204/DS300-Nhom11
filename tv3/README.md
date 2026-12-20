# TV3 · Mô hình hội thoại tiếng Việt

Tại thư mục gốc của nhánh codex/tv3-model, dùng môi trường TV2 theo tv2/requirements-tested.txt. Phần TV3 dùng lại thư viện của TV2. M8 cần Ollama ở localhost cổng 11434 với qwen2.5:3b. Tham số được cố định trong [rerank.py](rerank.py). Máy thử dùng Ollama model ID 357c53fb659c, CPU, context 4096 và nhiệt độ 0. Có thể dùng M7 khi không có Ollama.

~~~python
from tv3.engine import MusicEngine

engine = MusicEngine()  # Khởi tạo một lần cho tiến trình
session = engine.session()  # Mỗi người dùng một phiên
first = engine.reply(session, "Bước Qua Nhau của Vũ.", generate=None)
second = engine.reply(session, "Ưu tiên bài sau 2020")
for item in second["items"]:
    print(item["rank_tv3"], item["title"], item["reason"], item["reason_tv3"])
~~~

Mỗi lượt gọi reply tự cập nhật lịch sử. Không gọi record lần nữa. Phiên nằm trong RAM, mất khi tắt tiến trình. Đầu vào dài tối đa 1.000 ký tự. Dùng “đặt lại” để xóa sở thích và lịch sử phiên.

| Trạng thái | Xử lý |
|---|---|
| confirm | Chọn từ choices bằng “chọn 1” hoặc mã bài |
| clarify | Hỏi lại theo message, không tự chọn bài |
| ready | Đã trả 10 bài |
| shortfall | Trả 0–9 bài, hỏi trước khi nới điều kiện |
| feedback | Đã ghi nhận thích hoặc bỏ qua. Gửi “gợi ý tiếp” để lấy lượt mới |
| reset | Đã xóa trạng thái |

## Thứ hạng và bằng chứng

- M6 dùng cấu hình TV2 đã khóa. rank và rank_tv2 là hạng trong Top 100 gốc. score là điểm MMR. reason và evidence mô tả nguồn và thứ hạng TV2.
- M7 lọc các bài đã hiện, bài mẫu, bài bị chặn và metadata không đáp ứng điều kiện bắt buộc. Giữ 20 bài đầu sau lọc, trả tối đa 10 bài. Khi thiếu kết quả, không tự mở rộng ra toàn catalog.
- M8 gửi sở thích đã tách cùng ID tạm từ 1 đến N, tên, nghệ sĩ, nhãn và năm của N ứng viên cho Qwen. Kiểm tra đủ một hoán vị trước khi lấy Top 10. Trả thông tin từ V6, không dùng văn bản mô hình sinh để điền metadata. rank_tv3 là vị trí cuối. reason_tv3 là thông tin đối chiếu bộ lọc, có thể trống. Không diễn giải thành suy nghĩ của LLM.
- Khi mode là M7, fallback ghi disabled (chủ động tắt), insufficient_candidates (dưới 2 ứng viên) hoặc lỗi phản hồi. Timeout kết nối/đọc là 45 giây. NLU của luồng mặc định dùng quy tắc. Mood chỉ là tín hiệu mềm. Mã nghệ sĩ và nhãn có thể không đầy đủ.

## Kiểm tra và chạy lại

~~~powershell
python -X utf8 -B -m unittest discover -s tv3/tests
python -X utf8 -B -m tv3.evaluate replay_offline
python -X utf8 -B -m tv3.evaluate replay_local --live
python -X utf8 -B -m tv3.audit replay_local
~~~

Mỗi lần dùng tên mới để giữ kết quả cũ. Có thể kiểm tra ngay bản lưu bằng python -X utf8 -B -m tv3.audit live_v1. Lệnh audit không cần gọi LLM. Bộ [30 ca](tests/cases.csv) có các phản hồi lỗi giả lập cuối bảng. [Lần đầu](results/initial.json) dùng M7 và [lần chạy lại](results/live_v1.json) bật M8 sau sửa. Mỗi bản lưu đủ ID M6, nhóm sau lọc, kết quả cuối, thời gian và trạng thái. So sánh M6, M7 và kết quả thực tế trong cùng lượt, dùng chung lịch sử của phiên đó. Không so sánh trực tiếp tốc độ hai lượt chạy khác cấu hình.

Trong summary, m6, pool và items được tính trên Top 10, bỏ các ca mô phỏng lỗi. forbidden đếm mọi bài vi phạm điều kiện hoặc danh sách loại trừ. repeated đếm ID trùng trong một danh sách. satisfied cần ít nhất một kết quả và không có bài vi phạm. constrained chỉ xét lượt có điều kiện bắt buộc. live_ms tính từ đầu lượt có gọi Qwen tới khi trả kết quả, llm_ms đo riêng bước xếp hạng. Kiểm tra tính đúng của chương trình không thay thế khảo sát người nghe.

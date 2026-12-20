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
## Phase 9 · M9 chấm từng ứng viên

Khởi tạo bằng `MusicEngine(score_model="qwen2.5:3b", alpha=0.75)`. Dùng chung API reply và session. Bản mặc định MusicEngine() vẫn là M8. Truyền generate=None để giữ M7. Không gửi dữ liệu tới dịch vụ đám mây.

~~~python
from tv3.engine import MusicEngine

engine = MusicEngine(score_model="qwen2.5:3b", alpha=0.75)
s = engine.session()
trace = {}
result = engine.reply(s, "Bước Qua Nhau của Vũ.", trace=trace)
print(result["mode"], result["fallback"])
for r in result["items"]:
    print(r["rank_tv3"], r["title"], r["artist"])
~~~

Mỗi ứng viên nhận khóa cố định A–T. Mô hình nhận tối đa 20 ứng viên và metadata bài mẫu. JSON chứa điểm nguyên 0–9 cho từng khóa. Khóa lặp, thiếu khóa, sai kiểu, ngoài miền hoặc hết giờ đều kích hoạt M7. Điểm hợp lệ lưu theo thứ tự trace["pool"] trong trace["scores"]. Thứ tự M9 dựa trên điểm kết hợp

`alpha * (r_max - rank_tv2)/(r_max - r_min) + (1-alpha) * score/9`

Hai biên là hạng M6 tốt nhất và kém nhất trong chính nhóm ứng viên. Khi hòa điểm, giữ nguyên thứ tự M7. Đây là phép chuẩn hóa thứ hạng. Giá trị score MMR gốc do TV2 trả về vẫn được giữ nguyên. Trường mode cho biết phương pháp đã dùng.

### Chạy lại thí nghiệm

Môi trường cục bộ dùng Ollama qwen2.5:0.5b (a8b0c5157701) và qwen2.5:3b (357c53fb659c). Dùng tên thư mục mới khi chạy thử. Các tệp JSONL được nối tiếp theo thứ tự playlist để khôi phục khi bị ngắt. Chỉ tiếp tục với cùng phiên bản code, model và dữ liệu.

~~~powershell
python -X utf8 -B -m tv3.phase9 dev new_run
python -X utf8 -B -m tv3.phase9_score dev new_run
python -X utf8 -B -m tv3.phase9 holdout new_run
python -X utf8 -B -m tv3.phase9_score holdout new_run
python -X utf8 -B -m tv3.dialogue_study new_run --live
~~~

Có thể kiểm tra lại kết quả sẵn có bằng `python -X utf8 -B -m tv3.phase9_score holdout phase9_v2` mà không cần chạy LLM. [Thiết kế](results/phase9_plan.md) và [bảng kết quả](results/README.md) ghi rõ giới hạn. Bản thử mảng điểm phase9_v1 ở commit 495487b chỉ phục vụ chẩn đoán trên dev.

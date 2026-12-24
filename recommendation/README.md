# Mô hình khuyến nghị

`models/` chứa các phương pháp khuyến nghị. `recommender.py` cung cấp API `MusicRecommender` nhận danh sách mã bài và trả kết quả có thứ hạng. `results/` lưu các kết quả thực nghiệm cùng cấu hình và checkpoint.

```python
from recommendation.recommender import MusicRecommender

model = MusicRecommender()
results = model.suggest(["Z860A6I9"], top_k=10)
```

Chạy kiểm thử từ thư mục gốc bằng `python -X utf8 -B -m unittest discover -s recommendation -p 'test_*.py'`. Kết quả của dữ liệu Zing-only hiện tại nằm trong `reports/zing_only/`. Hồ sơ V6 được lưu riêng để đối chiếu lịch sử thực nghiệm.

# 🎧 V-MusicRec: Hệ Khuyến Nghị Âm Nhạc Việt Nam Đa Giai Đoạn Nhận Thức Cảm Xúc
> **Academic Prototype & Core Machine Learning Engine**  
> *Đồ án môn Hệ Khuyến Nghị (DS300) — Đại học Công nghệ Thông tin (UIT - VNU-HCM)*

---

## 📌 1. Giới Thiệu Tổng Quan
**V-MusicRec** là prototype học thuật nghiên cứu và triển khai hệ thống gợi ý âm nhạc Việt Nam, khai thác metadata, lời bài hát (lyrics TF-IDF), Funk SVD, Item-Based CF và dung hòa thứ hạng bằng **Reciprocal Rank Fusion (RRF)**. Benchmark dùng tương tác mô phỏng; kết quả chưa xác nhận chất lượng với người nghe thật.

Nhánh Emotion-aware lấy cảm hứng từ LEMON: tóm tắt lyrics được tạo cục bộ bằng LLM và biểu diễn bằng dense embeddings (BGE-M3). Đây là thử nghiệm tạo thay đổi thứ hạng, không phải mô hình đã chứng minh nhận diện tâm trạng hay tăng mức hài lòng của người nghe.

`vmusicrec` là package chuẩn, chứa mã nguồn, dữ liệu, artifacts và tài liệu của đồ án.

---

## 📊 2. Dữ Liệu & Thực Nghiệm
- **Catalog âm nhạc**: 5.459 bài hát hợp lệ từ hai nguồn **VMusic** và **dataViet**; trong đó 2.600 bài hát có lời đã qua kiểm duyệt (`lyrics_use_for_vector = True`) phục vụ biểu diễn nội dung TF-IDF và cảm xúc.
- **Tập tương tác Benchmark**: 120.000 lượt tương tác mô phỏng (Synthetic Data) trên 500 tài khoản người dùng theo phân phối Long-tail thực tế.
- **Chia tập dữ liệu**: 80% Train – 20% Test phân tầng theo từng tài khoản người dùng (Stratified Per-User Split).

---

## 🏛️ 3. Kiến Trúc Thuật Toán & Module Hệ Thống

```
vmusicrec/
├── data_pipeline/
│   ├── preprocessing.py        # Tiền xử lý catalog 5.459 bài & 120.000 tương tác
│   └── feature_extractor.py    # Trích xuất TF-IDF (char_wb 2-5) & nạp Emotion Embeddings
├── models/
│   ├── content_based.py        # Content-Based recommender và biểu diễn TF-IDF
│   ├── emotion_aware.py        # Kết hợp điểm nội dung và embedding cảm xúc
│   ├── funk_svd.py             # Funk SVD
│   └── item_based_cf.py        # Item-Based Collaborative Filtering
├── core_engines/
│   ├── popularity_engine.py    # Gợi ý bài hát thịnh hành (Bayesian-smoothed score)
│   ├── content_engine.py       # Content-Based (TF-IDF metadata + lyrics + user history)
│   ├── item_cf_engine.py       # Item-Based CF (Cosine similarity, k=60)
│   ├── funk_svd_engine.py      # Funk SVD SGD (k=16, lr=0.01, reg=0.01, 4 epochs)
│   ├── hybrid_rrf_engine.py    # Reciprocal Rank Fusion & Filter Masking
│   └── lemon_emotion_engine.py # Nhánh cảm xúc theo kiến trúc LEMON
├── evaluation/
│   ├── metrics.py              # Đánh giá: Precision, Recall, F1, NDCG, MRR, Hit Rate, MAE, RMSE
│   └── diversity.py            # Đa dạng: Intra-List Diversity (ILD@K), Overlap Rate, Long-tail Share
├── data/                        # Catalog VMusic/dataViet, dữ liệu mô phỏng và metadata
├── artifacts/
│   ├── trained/                 # Model và catalog dùng khi chạy CLI
│   └── emotion/                 # Emotion embeddings và summary đã tạo
├── emotion/                     # Tạo artifacts và chạy thực nghiệm emotion-aware
├── training/                    # Huấn luyện/cập nhật artifact chạy CLI
└── cli_backend.py              # Giao diện dòng lệnh 3 chế độ (popular, liked, emotion)
```

Các script ETL nằm trong `vmusicrec/data_pipeline/etl/`; notebook, tài liệu,
requirements và tài liệu tham khảo cũng được nhóm bên trong `vmusicrec/`.

---

## 🏆 4. Bảng Kết Quả Thực Nghiệm Benchmark (Top-10)

| Mô hình | Precision@10 | Recall@10 | F1@10 | NDCG@10 | MRR | Hit Rate@10 | ILD@10 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Popularity-Based** | 0.0594 | 0.0346 | 0.0434 | 0.0681 | 0.2009 | 0.4480 | 0.9476 |
| **Content-Based** | 0.0034 | 0.0021 | 0.0026 | 0.0036 | 0.0112 | 0.0340 | 0.6397 |
| **Item-Based CF** ($k=60$) | 0.0888 | 0.0522 | 0.0652 | 0.0988 | 0.2580 | 0.5980 | 0.9516 |
| **Funk SVD** (MAE=0.7665, RMSE=0.9701) | 0.0062 | 0.0037 | 0.0046 | 0.0051 | 0.0112 | 0.0560 | 0.9600 |
| **Hybrid RRF** ($w=[2.0, 0.1, 3.0, 0.25]$) | **0.0906** | **0.0531** | **0.0664** | **0.0999** | **0.2598** | **0.6240** | **0.9495** |

Các chỉ số là kết quả lần chạy notebook trên tương tác mô phỏng; không phải độ chính xác dự đoán sở thích người nghe thật. Nguồn chi tiết và giới hạn được ghi trong báo cáo đồ án.

### 🎭 Khảo Nghiệm Nhánh Cảm Xúc LEMON Với Trọng Số $\alpha$
Công thức hòa trộn: $\text{Score}_{\text{final}} = (1 - \alpha) \cdot \text{Score}_{\text{content}} + \alpha \cdot \text{Score}_{\text{emotion}}$

| Trọng số $\alpha$ | Chế độ | ILD@10 (Độ đa dạng) | Overlap@10 với Baseline |
|:---:|:---:|:---:|:---:|
| $\alpha = 0.00$ | Pure Content Baseline | 0.6813 | 100.0% |
| $\alpha = 0.25$ | LEMON Low Emotion | 0.6843 | 88.4% |
| **$\alpha = 0.50$** | **LEMON Balanced Blend** | **0.6909** (+0.0096) | **74.5%** |
| $\alpha = 0.75$ | LEMON High Emotion | 0.7074 | 57.8% |
| $\alpha = 1.00$ | Embedding-only ranking | 0.7743 | 33.3% |

> **Nhận xét thăm dò**: Ở $\alpha=0.5$, ILD@10 tăng từ **0.6813 lên 0.6909** và overlap top-10 với baseline là **74.5%** trên catalog hiện tại. Đây là thay đổi về thứ hạng/độ đa dạng biểu diễn, không phải bằng chứng rằng đề xuất hợp tâm trạng hơn.

---

## 💻 5. Hướng Dẫn Cài Đặt & Sử Dụng

### Cài Đặt Môi Trường
```bash
# Clone hoặc mở thư mục đồ án
cd "d:/Học tập/DS300/Đồ án"

# Kích hoạt virtual environment
.venv\Scripts\activate

# Cài đặt package ở chế độ development
pip install -e .
```

### Sử Dụng Giao Diện Dòng Lệnh (CLI)

#### 1. Gợi ý bài hát thịnh hành (Popular Mode)
```bash
python -m vmusicrec.cli_backend popular --top-k 10
# hoặc dùng alias CLI đã đăng ký:
vmusicrec popular --top-k 10
```

#### 2. Gợi ý theo bài hát yêu thích (Content-Based)
```bash
vmusicrec liked --track-id RgKAFK5djSk --top-k 10
```

#### 3. Gợi ý nhận thức cảm xúc theo kiến trúc LEMON
```bash
vmusicrec emotion --track-id RgKAFK5djSk --top-k 10 --emotion-weight 0.5
```

---

## 📓 6. Notebook Thực Nghiệm Tái Lập
Mở và chạy file notebook **`V_MusicRec_LEMON_Benchmark.ipynb`** trên Jupyter Lab hoặc Visual Studio Code để kiểm tra toàn bộ luồng:
- Nạp dữ liệu & kiểm tra số lượng catalog.
- Huấn luyện 4 engine thành phần.
- Chạy benchmark Hybrid RRF trên tập Test.
- Thực nghiệm quét trọng số cảm xúc LEMON $\alpha \in [0.0, 1.0]$.
- Thao tác trực tiếp với Python API và Backend CLI.

---

## 👥 7. Nhóm Tác Giả & Bản Quyền
- **Học phần**: Hệ Khuyến Nghị (DS300)
- **Đơn vị**: Khoa Khoa học Dữ liệu, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM

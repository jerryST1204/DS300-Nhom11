"""Tạo lại bốn biểu đồ SVG từ các JSON gốc, chỉ dùng thư viện chuẩn."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent
RESULTS = DOCS.parent / "results"
OUT = DOCS / "figures"
TEAL, BLUE, INK = "#00796B", "#415C9F", "#142F46"


def read(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def chart(name, title, note, labels, series, limit=0.6, percent=True):
    height = 211 + len(labels) * 74
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" width="1120" height="{height}">',
           f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif">']

    def text(x, y, content, size=21, color=INK, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(content)}</text>')

    text(32, 46, title, 32, weight=700)
    text(33, 81, note, 20)
    for j, (label, color, _) in enumerate(series):
        x = 34 + 365*j
        svg.append(f'<rect x="{x}" y="106" width="18" height="18" fill="{color}"/>')
        text(x + 27, 122, label, 20)
    for i, label in enumerate(labels):
        y = 168 + 74*i
        text(32, y+7, label, 21, weight=600)
        for j, (_, color, values) in enumerate(series):
            value = values[i]
            width = 730 * value / limit
            cy = y + (j - (len(series)-1)/2)*27
            svg.append(f'<rect x="232" y="{cy-10}" width="730" height="20" fill="#F0F4F7"/>')
            svg.append(f'<rect x="232" y="{cy-10}" width="{width:.2f}" height="20" fill="{color}"/>')
            number = (f"{value:.2%}" if percent else f"{value:.4f}").replace(".", ",")
            text(1085, cy+7, number, 21, color, 700, "end")
    text(32, height-20, "DS300  /  Nhóm 11     •     TV2     •     V6 Full", 17, "#526777")
    svg.append("</g></svg>")
    (OUT / (name+".svg")).write_text("\n".join(svg), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    names = ["M0  Popular", "M1  Item-KNN", "M2  ALS", "M3  Content", "M4  Two-Tower",
             "M5  Hybrid RRF", "M6  MMR"]
    val = [read(f"validation/m{i}_validation.json") for i in range(7)]
    test = read("test/full_test.json")["metrics"]
    scores = [test[f"m{i}"]["recall@100"] for i in range(7)]
    chart("test", "Hybrid RRF và MMR cùng đạt Recall@100 cao nhất",
          "158 truy vấn Test  ·  MMR chỉ đổi thứ tự trong cùng 100 ứng viên.",
          names, [("Recall@100", TEAL, scores)])
    chart("splits", "Recall@100 trên hai tập truy vấn",
          "Tỷ lệ lượt đích chưa gặp trong Full Train là 21,76% trên Validation và 2,26% trên Test.",
          names, [("Validation (341 truy vấn)", BLUE, [v["metrics"]["recall@100"] for v in val]),
                  ("Test (158 truy vấn)", TEAL, scores)])
    trials = val[3]["trials"]
    chart("features", "M3 đạt Recall@100 cao nhất khi bỏ Audio",
          "Validation  ·  Mỗi lần chỉ bỏ một đặc trưng. Emotion có độ phủ lớn nhất.",
          ["Đủ bốn loại", "Bỏ Emotion", "Bỏ Summary", "Bỏ Lyrics", "Bỏ Audio"],
          [("Recall@100", TEAL, [trials[n]["recall@100"] for n in
                                 ("all", "without_emotion", "without_summary", "without_lyrics", "without_audio")])])
    trials = val[6]["trials"]
    keys = ["1.0", "0.9", "0.75", "0.5", "0.25"]
    chart("mmr", "M6 tăng độ đa dạng khi giảm λ",
          "Validation  ·  So sánh từng chỉ số theo λ. Mốc 1,00 giữ thứ tự M5. TV2 chọn 0,90.",
          ["λ = " + f"{float(k):.2f}".replace(".", ",") for k in keys],
          [(k.upper(), color, [trials[i][k] for i in keys]) for k, color in
           [("ndcg@10", BLUE), ("ild@10", TEAL)]], limit=0.4, percent=False)


if __name__ == "__main__":
    main()

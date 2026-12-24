"""Build a polished 15-slide 16:9 Seminar presentation synced with locked VieMuse 28k results."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reports/slides/assets"
OUT = ROOT / "reports/slides/VieMuse_28k_Seminar.pptx"

# Cohesive academic palette
NAVY = RGBColor(0x1E, 0x3A, 0x5F)
NAVY_DARK = RGBColor(0x12, 0x26, 0x3F)
BLUE = RGBColor(0x2E, 0x5B, 0x88)
TEAL = RGBColor(0x1F, 0x8A, 0x70)
TEAL_LIGHT = RGBColor(0xE6, 0xF4, 0xF1)
ORANGE = RGBColor(0xC8, 0x6D, 0x3B)
ORANGE_LIGHT = RGBColor(0xFD, 0xF1, 0xEA)
BLUE_LIGHT = RGBColor(0xEC, 0xF3, 0xFA)
SLATE = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x0F, 0x17, 0x2A)
FONT = "Segoe UI"
TOTAL_SLIDES = 15


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    shp.shadow.inherit = False
    return shp


def text_box(slide, left, top, width, height, text, size=14, color=TEXT, bold=False, italic=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.2):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def bullets(slide, left, top, width, height, items, size=13.5, color=TEXT, space_after=8, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run()
            r0.text = "▪  " + lead + " "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "▪  " + item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def header(slide, eyebrow, title, page_num):
    set_bg(slide, BG)
    rect(slide, 0, 0, 13.333, 0.08, TEAL)
    text_box(slide, 0.65, 0.28, 9.0, 0.3, eyebrow.upper(), size=10, color=TEAL, bold=True)
    text_box(slide, 0.65, 0.56, 12.0, 0.55, title, size=25, color=NAVY, bold=True)
    rect(slide, 0.65, 1.18, 12.03, 0.02, BORDER)
    # Footer
    text_box(slide, 0.65, 7.08, 9.0, 0.3, "DS300 · Hệ khuyến nghị · VieMuse 28k (Missing-Modality)",
             size=9, color=MUTED)
    text_box(slide, 11.4, 7.08, 1.28, 0.3, f"{page_num} / {TOTAL_SLIDES}",
             size=9, color=MUTED, bold=True, align=PP_ALIGN.RIGHT)


def card(slide, left, top, width, height, accent=TEAL, fill=WHITE):
    rect(slide, left, top, width, height, fill, border_color=BORDER, border_pt=0.8, rounded=True)
    if accent is not None:
        rect(slide, left, top, width, 0.07, accent)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def styled_table(slide, left, top, width, height, headers, rows, col_widths, font_size=11.5, highlight_rows=()):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers),
                                       Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for ci, w in enumerate(col_widths):
        tbl.columns[ci].width = Inches(w)

    def set_cell(cell, text, bg_rgb, fg_rgb, bold=False, align=PP_ALIGN.CENTER, fsize=font_size):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_rgb
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = str(text)
        r.font.name = FONT
        r.font.size = Pt(fsize)
        r.font.bold = bold
        r.font.color.rgb = fg_rgb

    for ci, h in enumerate(headers):
        al = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        set_cell(tbl.cell(0, ci), h, NAVY, WHITE, bold=True, align=al, fsize=font_size)

    for ri, row in enumerate(rows):
        is_hl = ri in highlight_rows
        bg = TEAL_LIGHT if is_hl else (WHITE if ri % 2 == 0 else RGBColor(0xF1, 0xF5, 0xF9))
        for ci, val in enumerate(row):
            al = PP_ALIGN.LEFT if ci == 0 else (PP_ALIGN.LEFT if ci == 1 and headers[1] == "Mô hình" else PP_ALIGN.CENTER)
            fg = NAVY if (is_hl and ci in (0, 1)) else TEXT
            set_cell(tbl.cell(ri + 1, ci), val, bg, fg, bold=is_hl, align=al, fsize=font_size)
    return tbl_shape


def add_pic_fit(slide, path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def export_png_assets():
    src = ROOT / "reports/paper/make_figures.py"
    code = src.read_text(encoding="utf8")
    ASSETS.mkdir(parents=True, exist_ok=True)
    code = code.replace('OUT = Path(__file__).resolve().parent / "figures"',
                        f'OUT = Path(r"{ASSETS.resolve()}")')
    code = code.replace(".pdf", ".png")
    code = code.replace("fig.savefig(OUT / ", "fig.savefig(dpi=300, fname=OUT / ")
    ns = {"__file__": str(src.resolve())}
    exec(compile(code, "make_figures_png", "exec"), ns)


def build():
    if not all((ASSETS / f).exists() for f in ("architecture.png", "retrieval.png", "ablation.png", "diversity.png")):
        export_png_assets()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # Slide 1: Cover
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY_DARK)
    rect(s, 0, 0, 0.22, 7.5, TEAL)
    rect(s, 9.6, 0, 3.733, 7.5, NAVY)
    rect(s, 9.6, 0, 0.04, 7.5, TEAL)

    text_box(s, 0.85, 1.35, 8.2, 0.4, "DS300 · HỆ KHUYẾN NGHỊ · SEMINAR & BÁO CÁO ĐỒ ÁN",
             size=11.5, color=RGBColor(0x7D, 0xD3, 0xC0), bold=True)
    text_box(s, 0.85, 1.95, 8.3, 1.7,
             "VieMuse: Hệ khuyến nghị nhạc Việt theo hội thoại",
             size=40, color=WHITE, bold=True, line_spacing=1.12)
    text_box(s, 0.85, 3.75, 8.1, 0.8,
             "Kiến trúc đa phương thức xử lý Missing-Modality\ntrên toàn bộ danh mục 28.665 bài hát ZingMP3",
             size=18, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.35)
    rect(s, 0.85, 4.95, 2.2, 0.06, ORANGE)
    text_box(s, 0.85, 5.25, 8.0, 0.8,
             "Khoa Khoa học và Kỹ thuật Thông tin\nTrường Đại học Công nghệ Thông tin, ĐHQG-HCM",
             size=13, color=RGBColor(0x94, 0xA3, 0xB8), line_spacing=1.4)

    # Right summary panel on cover
    text_box(s, 10.05, 1.6, 2.9, 0.4, "THÀNH VIÊN NHÓM", size=11, color=RGBColor(0x7D, 0xD3, 0xC0), bold=True)
    text_box(s, 10.05, 2.05, 2.95, 1.4,
             "Huỳnh Khánh Hưng\n24520590@gm.uit.edu.vn\n\nLê Phong Phú\n24521355@gm.uit.edu.vn\n\nPhạm Ngọc Huấn\n24520581@gm.uit.edu.vn",
             size=12, color=WHITE, line_spacing=1.25)
    rect(s, 10.05, 4.8, 2.7, 0.02, RGBColor(0x33, 0x56, 0x7E))
    text_box(s, 10.05, 5.05, 2.9, 0.4, "QUY MÔ HỆ THỐNG", size=11, color=RGBColor(0x7D, 0xD3, 0xC0), bold=True)
    text_box(s, 10.05, 5.45, 2.9, 1.2,
             "28.665 bài hát ZingMP3\n7 phương pháp / tầng\n205 Frozen Fresh playlists\n30 kịch bản Web demo",
             size=12, color=RGBColor(0xE2, 0xE8, 0xF0), line_spacing=1.45)
    add_notes(s, "Chào thầy/cô và các bạn. Hôm nay nhóm xin trình bày đồ án VieMuse — hệ khuyến nghị nhạc Việt theo hội thoại tiếng Việt trên toàn bộ 28.665 bài hát ZingMP3. Thời lượng trình bày khoảng 16 phút, dành 4 phút hỏi đáp.")

    # ------------------------------------------------------------------
    # Slide 2: Problem & Motivation
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "01 · Bối cảnh & Bài toán", "Conversational Music Recommendation cho nhạc Việt", 2)

    card(s, 0.65, 1.55, 5.75, 5.0, accent=BLUE)
    text_box(s, 0.95, 1.85, 5.15, 0.45, "Kịch bản người dùng thực tế", size=17, color=NAVY, bold=True)
    bullets(s, 0.95, 2.45, 5.15, 3.8, [
        ("Lượt 1:", "“Gợi ý nhạc giống Bước Qua Nhau của Vũ.” → Nhận diện bài mẫu (seed) tiếng Việt."),
        ("Lượt 2:", "“Chỉ lấy 3 bài nhạc Việt, tránh remix.” → Áp dụng Hard Constraints & phủ định."),
        ("Lượt 3:", "“Thêm 3 bài nữa chưa gợi ý.” → Duy trì Dialogue State & chống lặp."),
        ("Bài toán offline:", "Automatic Playlist Continuation (APC) — từ 3 seed dự đoán các bài còn lại."),
    ], size=13.5, space_after=12)

    # 3 challenge cards on right
    challenges = [
        ("Thiếu lịch sử nghe cá nhân", "Chưa có bộ dữ liệu user-item Việt Nam công khai; dùng playlist co-occurrence trên ZingMP3 làm tín hiệu đại diện.", ORANGE),
        ("Missing-Modality không đồng đều", "Song Text/Summary phủ 100%, nhưng Audio chỉ phủ 77,68% và Lyrics phủ 50,91%. Lọc cứng làm mất 55,60% danh mục.", TEAL),
        ("Nhiễu từ đặc trưng thô", "Raw Audio (28 chỉ số) và Lyrics trùng chủ đề dễ gây nhiễu cho phép đo cosine tuyến tính nếu không học lọc nhiễu.", BLUE),
    ]
    for i, (t, d, col) in enumerate(challenges):
        yy = 1.55 + i * 1.72
        card(s, 6.75, yy, 5.93, 1.52, accent=col)
        text_box(s, 7.02, yy + 0.22, 5.4, 0.36, f"Thách thức {i+1}: {t}", size=14.5, color=NAVY, bold=True)
        text_box(s, 7.02, yy + 0.64, 5.4, 0.72, d, size=12.5, color=SLATE, line_spacing=1.28)
    add_notes(s, "Mục tiêu là xây dựng hệ khuyến nghị nhạc Việt tương tác qua hội thoại nhiều lượt. Ba thách thức lớn nhất là: chỉ có tín hiệu đồng xuất hiện playlist, độ phủ Audio/Lyrics không đều, và nhiễu từ đặc trưng âm học thô.")

    # ------------------------------------------------------------------
    # Slide 3: Contributions (3 KPI pillars)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "02 · Tổng quan đóng góp", "Ba trụ cột chính của VieMuse 28k", 3)

    pillars = [
        ("28.665", "BÀI HÁT ZINGMP3", "Dữ liệu & Kiểm toán",
         ["Bảo toàn 100% catalog gốc (không lọc cứng 12k)",
          "Chuẩn hóa ID/bí danh, gắn SHA-256 manifest",
          "Multi-threshold Jaccard audit: 0 cặp ≥ 0,9"], BLUE),
        ("80/10/10", "MISSING-MODALITY", "Kiến trúc tách vai trò",
         ["Content Cosine (không học): Song Text + Summary",
          "Two-Tower (có học): Audio/Lyrics + binary mask",
          "Không LLM ở luồng mặc định → 0 hallucinated IDs"], TEAL),
        ("5 / 5", "ĐỘ ĐO THẮNG V7", "Benchmark & Demo Web",
         ["NDCG@10 tăng có ý nghĩa trên cả 4 tập",
          "Vượt V7 cả 5/5 độ đo trên 205 Fresh playlists",
          "Web demo local vượt 30/30 kịch bản (40 lượt)"], ORANGE),
    ]
    for i, (num, sub, title, pts, col) in enumerate(pillars):
        xx = 0.65 + i * 4.10
        card(s, xx, 1.60, 3.84, 4.95, accent=col)
        text_box(s, xx + 0.25, 1.95, 3.34, 0.85, num, size=40, color=col, bold=True, align=PP_ALIGN.CENTER)
        text_box(s, xx + 0.25, 2.82, 3.34, 0.35, sub, size=11, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
        rect(s, xx + 0.5, 3.28, 2.84, 0.02, BORDER)
        text_box(s, xx + 0.25, 3.45, 3.34, 0.4, title, size=16, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        bullets(s, xx + 0.25, 3.98, 3.34, 2.35, pts, size=12.5, space_after=10)
    add_notes(s, "Slide tóm tắt 3 đóng góp cốt lõi của đồ án: bộ dữ liệu sạch 28.665 bài, kiến trúc Missing-Modality tách vai trò đặc trưng, và kết quả thắng trọn vẹn 5/5 độ đo trên tập Fresh 205 playlist kèm demo Web.")

    # ------------------------------------------------------------------
    # Slide 4: Related Work
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "03 · Nghiên cứu liên quan", "Kế thừa và định vị của VieMuse", 4)

    headers = ["Công trình", "Hướng tiếp cận chính", "Điểm VieMuse kế thừa / khác biệt"]
    rows = [
        ["Bendada et al.\n(ACM SIGIR 2023)", "Khung Represent-Then-Aggregate cho APC quy mô lớn (Deezer / MPD).",
         "Tách biểu diễn bài hát khỏi tổng hợp truy vấn từ seed; kết hợp cả CF và CB."],
        ["De Pauw & Goethals\n(ACM RecSys 2024)", "Phân tích xác suất cho unknown interactions trong Implicit Matrix Factorization.",
         "Dùng ma trận nhị phân thưa; phân biệt ô chưa quan sát với phản hồi không thích."],
        ["Garg et al. (2026)\nMuseChat · TALKPLAY", "Hybrid retrieval + RRF + constrained reranking; hội thoại đa phương thức.",
         "Giữ RRF đa nguồn cho nhạc Việt; dùng NLU/DST quy tắc ở luồng mặc định để bảo đảm hard constraints."],
        ["BGE-M3 (2024)\nBruch et al. (TOIS 2024)", "Multilingual dense embedding; phân tích độ ổn định của RRF trong hybrid retrieval.",
         "Mã hóa tiếng Việt 1.024d (Song Text, Summary, Lyrics); RRF dung hòa điểm khác thang."],
        ["Jannach (2023)\nLiu et al. (ICDE 2023)", "Multi-objective recommendation và cá nhân hóa đa dạng hóa (diversification).",
         "Kết hợp MMR (nội dung) + Artist Diversification (phiên); báo cáo song song ILD@10 & Cov@100."],
    ]
    styled_table(s, 0.65, 1.55, 12.03, 5.0, headers, rows, [2.75, 4.45, 4.83], font_size=12)
    add_notes(s, "Nhóm tổng hợp 4 nhóm nghiên cứu uy tín gần đây (SIGIR 2023, RecSys 2024, TOIS 2024, ICDE 2023, CVPR 2024). Trọng tâm bài toán kế thừa mạnh khung APC của Bendada et al. (SIGIR 2023) và hybrid RRF của Garg et al. (2026).")

    # ------------------------------------------------------------------
    # Slide 5: Dataset & Jaccard Audit
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "04 · Dữ liệu & Kiểm toán", "Danh mục ZingMP3 28.665 bài và kiểm tra rò rỉ", 5)

    # Top 4 KPI strip
    kpis = [
        ("28.665", "Bài hát chuẩn hóa", BLUE),
        ("3.285", "Playlist Train", TEAL),
        ("341 / 158", "Val / Test gốc", NAVY),
        ("0 cặp", "Trùng ID & J ≥ 0,9", ORANGE),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        xx = 0.65 + i * 3.06
        card(s, xx, 1.52, 2.85, 1.25, accent=col)
        text_box(s, xx + 0.15, 1.72, 2.55, 0.55, val, size=27, color=col, bold=True, align=PP_ALIGN.CENTER)
        text_box(s, xx + 0.15, 2.30, 2.55, 0.35, lbl, size=11.5, color=SLATE, align=PP_ALIGN.CENTER)

    # Left: Feature coverage table
    text_box(s, 0.65, 3.10, 6.2, 0.4, "Độ phủ bốn nguồn đặc trưng (data/manifest.json)", size=14.5, color=NAVY, bold=True)
    styled_table(s, 0.65, 3.55, 6.45, 2.95,
                 ["Nguồn đặc trưng", "Số chiều", "Số bài", "Độ phủ"],
                 [
                     ["Song Text (BGE-M3)", "1.024", "28.665", "100,0%"],
                     ["Metadata Summary (BGE-M3)", "1.024", "28.665", "100,0%"],
                     ["Audio Features (tempo/chroma/MFCC)", "28", "22.267", "77,68%"],
                     ["Lyrics Embedding (BGE-M3)", "1.024", "14.594", "50,91%"],
                 ],
                 [3.25, 0.95, 1.15, 1.10], font_size=11.5)

    # Right: Jaccard audit table
    text_box(s, 7.45, 3.10, 5.2, 0.4, "Kiểm toán Jaccard đa ngưỡng (tập 28k)", size=14.5, color=NAVY, bold=True)
    styled_table(s, 7.45, 3.55, 5.23, 2.40,
                 ["Cặp phân vùng", "≥ 0,7", "≥ 0,8", "≥ 0,9", "Max J"],
                 [
                     ["Train – Val", "21", "7", "0", "0,8684"],
                     ["Train – Test", "27", "13", "0", "0,8750"],
                     ["Val – Test", "3", "0", "0", "0,7879"],
                 ],
                 [1.75, 0.78, 0.78, 0.78, 1.14], font_size=11.5)
    text_box(s, 7.45, 6.08, 5.23, 0.6,
             "▪  13 cặp Train–Test (J ≥ 0,8) ứng với 11 playlist Test → tách riêng làm sensitivity check (147 truy vấn).\n▪  Cặp J = 0,905 trước đây chỉ xuất hiện khi lọc cứng 12k.",
             size=11, color=SLATE, line_spacing=1.3)
    add_notes(s, "Điểm mạnh về Data Engineering: toàn bộ tệp dữ liệu được kiểm chứng bằng SHA-256. Trên tập 28k đầy đủ, không có cặp playlist nào trùng ID hoặc có Jaccard >= 0.9. Ở ngưỡng 0.8 có 11 playlist Test được chạy kiểm tra độ nhạy riêng.")

    # ------------------------------------------------------------------
    # Slide 6: System Architecture
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "05 · Kiến trúc hệ thống", "Ba tầng xử lý của VieMuse 28k", 6)

    rect(s, 0.65, 1.48, 12.03, 4.18, WHITE, border_color=BORDER, border_pt=0.8, rounded=True)
    add_pic_fit(s, ASSETS / "architecture.png", 0.82, 1.62, 11.7, 3.9)

    notes_row = [
        ("Tầng 1 — Hội thoại", "NLU quy tắc tiếng Việt + DST tách biệt Hard Constraints và Soft Preferences.", BLUE),
        ("Tầng 2 — Truy xuất & Xếp hạng", "4 nguồn (CF + CB) hợp nhất bằng RRF (k=10) rồi đa dạng hóa với MMR (λ=0,90).", TEAL),
        ("Tầng 3 — Phản hồi", "Lọc ràng buộc cứng, loại bài đã xem/chặn, đa dạng nghệ sĩ & giải thích có bằng chứng.", ORANGE),
    ]
    for i, (t, d, col) in enumerate(notes_row):
        xx = 0.65 + i * 4.10
        card(s, xx, 5.82, 3.84, 1.05, accent=col)
        text_box(s, xx + 0.18, 5.95, 3.48, 0.30, t, size=12.5, color=NAVY, bold=True)
        text_box(s, xx + 0.18, 6.27, 3.48, 0.50, d, size=11, color=SLATE, line_spacing=1.2)
    add_notes(s, "Sơ đồ 3 tầng chạy từ trái sang phải. Luồng mặc định không phụ thuộc LLM nên độ trễ thấp, kết quả tất định và không bịa mã bài hát.")

    # ------------------------------------------------------------------
    # Slide 7: Tier 1 & Tier 3
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "06 · Tầng Hội thoại & Hậu xử lý", "NLU tiếng Việt, Dialogue State Tracking & Lọc an toàn", 7)

    card(s, 0.65, 1.55, 5.82, 4.95, accent=BLUE)
    text_box(s, 0.95, 1.85, 5.2, 0.42, "Tầng 1 · Hiểu yêu cầu & Quản lý phiên", size=17, color=NAVY, bold=True)
    bullets(s, 0.95, 2.40, 5.2, 3.8, [
        ("Chuẩn hóa tiếng Việt:", "Xử lý không dấu, đ/Đ, bí danh nghệ sĩ và khớp mờ tên bài trong toàn bộ catalog."),
        ("Tách ràng buộc rõ ràng:", "Hard Constraints (ngôn ngữ, thể loại, năm, phủ định) vs Soft Preferences (tâm trạng, ngữ cảnh)."),
        ("Dialogue State Tracking:", "Lưu seed, điều kiện, bài đã hiển thị, bài thích/bị chặn theo từng phiên độc lập."),
        ("Xử lý mơ hồ:", "Khi trùng tên hoặc thiếu dữ kiện → chủ động hỏi xác nhận kèm lựa chọn thật trong danh mục."),
    ], size=13, space_after=12)

    card(s, 6.86, 1.55, 5.82, 4.95, accent=ORANGE)
    text_box(s, 7.16, 1.85, 5.2, 0.42, "Tầng 3 · Lọc cứng & Giải thích minh bạch", size=17, color=NAVY, bold=True)
    bullets(s, 7.16, 2.40, 5.2, 3.8, [
        ("Kiểm soát tuyệt đối:", "Loại bỏ seed, bài trùng, bài đã xem/bị chặn và bài vi phạm Hard Constraints."),
        ("Artist Diversification:", "Khi không chỉ định nghệ sĩ, nếu một nghệ sĩ xuất hiện 3 lần → đổi bài trong 4 vị trí kế cận."),
        ("Dự phòng Cold-start:", "Không có bài mẫu → lọc theo điều kiện rồi xếp hạng theo độ phổ biến Train (Most Popular)."),
        ("Giải thích có bằng chứng:", "Hiển thị thứ hạng từ các nguồn và đặc điểm khớp — 0 hallucinated IDs."),
    ], size=13, space_after=12)
    add_notes(s, "Tầng 1 và Tầng 3 bảo đảm trải nghiệm hội thoại thực tế: hiểu đúng phủ định, nhớ phiên qua nhiều lượt, không bao giờ gợi ý bài bị cấm hoặc bịa mã bài hát.")

    # ------------------------------------------------------------------
    # Slide 8: Tier 2 — 4 Sources & Missing-Modality
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "07 · Tầng 2 · Retrieval", "Bốn nguồn truy xuất & cơ chế Missing-Modality", 8)

    grid = [
        ("Item-KNN  (CF · Memory-based)", "k = 200 láng giềng",
         "Đo độ tương đồng cosine giữa các cột của ma trận tương tác nhị phân R. Cộng dồn điểm từ tối đa 200 láng giềng dương cho mỗi seed.", BLUE, 0.65, 1.55),
        ("Implicit ALS  (CF · Model-based)", "64 factors · α = 40 · reg = 0,1",
         "Phân rã ma trận thành latent factors (10 vòng). Tương tác có độ tin cậy 1+α; ô trống trọng số 1. Giải trực tiếp hồ sơ từ các seed.", BLUE, 6.86, 1.55),
        ("Content Cosine  (CB · Memory-based)", "Song Text 50% + Summary 50%",
         "So khớp cosine không huấn luyện. Khóa Lyrics = 0, Audio = 0 để tránh nhiễu âm học thô và giữ trọn tín hiệu nghệ sĩ, thể loại, năm.", TEAL, 0.65, 4.18),
        ("Two-Tower  (CB/Hybrid · Model-based)", "2.078 → 64d · 80/10/10 + mask",
         "Nhận [√0,8 e ∥ √0,1 mᵃa ∥ √0,1 mˡl ∥ 0,1 mᵃ ∥ 0,1 mˡ]. Điền 0 khi thiếu Audio/Lyrics kèm cờ nhị phân; học bằng in-batch softmax (5 epochs, seed 42).", ORANGE, 6.86, 4.18),
    ]
    for title, badge, desc, col, xx, yy in grid:
        card(s, xx, yy, 5.82, 2.38, accent=col)
        text_box(s, xx + 0.25, yy + 0.22, 5.32, 0.38, title, size=15.5, color=NAVY, bold=True)
        pill = rect(s, xx + 0.25, yy + 0.68, 3.25, 0.36, BLUE_LIGHT if col == BLUE else (TEAL_LIGHT if col == TEAL else ORANGE_LIGHT), rounded=True)
        text_box(s, xx + 0.30, yy + 0.70, 3.15, 0.32, badge, size=11, color=col, bold=True, valign=MSO_ANCHOR.MIDDLE)
        text_box(s, xx + 0.25, yy + 1.18, 5.32, 1.05, desc, size=12.5, color=SLATE, line_spacing=1.3)
    add_notes(s, "Hệ thống cân đối 2 nguồn Collaborative Filtering (Item-KNN, ALS) và 2 nguồn Content-Based (Content Cosine không học, Two-Tower có học). Điểm sáng là cơ chế zero-masking + 2 cờ nhị phân giúp Two-Tower chạy trên trọn bộ 28.665 bài.")

    # ------------------------------------------------------------------
    # Slide 9: RRF & MMR tuning on Validation
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "08 · Hợp nhất & Tái xếp hạng", "Lựa chọn RRF (k=10, equal) và MMR (λ=0,90) trên Validation", 9)

    card(s, 0.65, 1.52, 5.80, 1.85, accent=TEAL)
    text_box(s, 0.92, 1.72, 5.25, 0.36, "Reciprocal Rank Fusion (RRF)", size=15.5, color=NAVY, bold=True)
    text_box(s, 0.92, 2.15, 5.25, 0.45, "s_RRF(i) = Σ  1 / (k + rank_m(i))", size=17, color=TEAL, bold=True)
    text_box(s, 0.92, 2.66, 5.25, 0.55, "Dung hòa 4 nguồn có thang điểm khác nhau; khóa k = 10, trọng số đều [1, 1, 1, 1].",
             size=12, color=SLATE, line_spacing=1.25)

    card(s, 6.88, 1.52, 5.80, 1.85, accent=ORANGE)
    text_box(s, 7.15, 1.72, 5.25, 0.36, "Maximal Marginal Relevance (MMR)", size=15.5, color=NAVY, bold=True)
    text_box(s, 7.15, 2.15, 5.25, 0.45, "λ · ŝ(i) − (1 − λ) · max sim(i, j)", size=17, color=ORANGE, bold=True)
    text_box(s, 7.15, 2.66, 5.25, 0.55, "Hoán vị lại Top 100 của RRF (Recall@100 không đổi); sim tính bằng cosine trên Song Text.",
             size=12, color=SLATE, line_spacing=1.25)

    text_box(s, 0.65, 3.68, 5.8, 0.38, "Quét rrf_k trên 341 Validation", size=14, color=NAVY, bold=True)
    styled_table(s, 0.65, 4.10, 5.80, 2.42,
                 ["rrf_k", "NDCG@10", "Recall@100", "Hit@10"],
                 [
                     ["10 (chọn)", "0,4198", "58,32%", "81,82%"],
                     ["20", "0,4194", "58,34%", "82,40%"],
                     ["40", "0,4027", "58,49%", "81,23%"],
                     ["60 (V7 cũ)", "0,3944", "58,53%", "80,65%"],
                 ],
                 [1.45, 1.45, 1.45, 1.45], font_size=11.5, highlight_rows=(0,))

    text_box(s, 6.88, 3.68, 5.8, 0.38, "Quét trọng số RRF [KNN, ALS, CB, TT]", size=14, color=NAVY, bold=True)
    styled_table(s, 6.88, 4.10, 5.80, 2.42,
                 ["Cấu hình", "NDCG@10", "Recall@100", "Hit@10"],
                 [
                     ["equal [1,1,1,1]", "0,4196", "58,30%", "81,82%"],
                     ["collab [1.5,1.5,0.5,0.5]", "0,3253", "57,26%", "70,09%"],
                     ["als_heavy [1.2,1.5,0.7,0.6]", "0,3391", "58,05%", "74,49%"],
                     ["tower_heavy [0.8,0.8,1,1.4]", "0,4216", "57,67%", "79,77%"],
                 ],
                 [2.35, 1.15, 1.15, 1.15], font_size=11, highlight_rows=(0,))
    add_notes(s, "Giảm rrf_k từ 60 xuống 10 tăng mạnh NDCG@10 (+0.0254) và Hit@10 (+1.17 điểm %) mà chỉ đổi -0.21 điểm % Recall@100. Trọng số đều [1,1,1,1] đạt cân bằng tối ưu giữa cả 3 chỉ số.")

    # ------------------------------------------------------------------
    # Slide 10: Benchmark Setup & Metrics
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "09 · Thiết lập Benchmark", "Bốn tập đánh giá & năm độ đo Accuracy / Beyond-Accuracy", 10)

    text_box(s, 0.65, 1.48, 6.1, 0.38, "Bốn tập đánh giá (đối sánh cùng catalog 28.665 bài)", size=14.5, color=NAVY, bold=True)
    sets_cards = [
        ("Validation · 341 truy vấn", "Chọn siêu tham số và khóa cấu hình trước khi chấm Test/Fresh.", BLUE),
        ("Test đầy đủ · 158 truy vấn", "Toàn bộ phân vùng Test gốc (không bị cắt mẫu xuống 53 như bản 12k).", TEAL),
        ("Test lọc Jaccard < 0,8 · 147 truy vấn", "Sensitivity check loại bỏ 11 playlist có cặp Train–Test đạt J ≥ 0,8.", NAVY),
        ("Frozen Fresh Test · 205 truy vấn", "Sàng lọc từ 2.711 URL ZingMP3 mới (J < 0,9); chọn seed bằng SHA-256.", ORANGE),
    ]
    for i, (t, d, col) in enumerate(sets_cards):
        yy = 1.98 + i * 1.15
        card(s, 0.65, yy, 6.15, 0.98, accent=col)
        text_box(s, 0.90, yy + 0.14, 5.65, 0.32, t, size=13.5, color=NAVY, bold=True)
        text_box(s, 0.90, yy + 0.48, 5.65, 0.40, d, size=11.5, color=SLATE)

    text_box(s, 7.20, 1.48, 5.5, 0.38, "Năm độ đo + Kiểm định thống kê", size=14.5, color=NAVY, bold=True)
    styled_table(s, 7.20, 1.98, 5.48, 3.65,
                 ["Độ đo", "Ý nghĩa đánh giá"],
                 [
                     ["NDCG@10", "Chất lượng xếp hạng Top 10 (ưu tiên vị trí cao)."],
                     ["Recall@100", "Tỷ lệ bài đích được tìm thấy trong Top 100."],
                     ["Hit@10", "Tỷ lệ truy vấn có ≥ 1 bài đích ở Top 10."],
                     ["ILD@10", "Đa dạng nội dung Top 10 (cosine Song Text)."],
                     ["Coverage@100", "Tỷ lệ bài khác nhau được gợi ý trên 28.665 bài."],
                 ],
                 [1.75, 3.73], font_size=11.5)
    card(s, 7.20, 5.82, 5.48, 0.78, accent=TEAL, fill=TEAL_LIGHT)
    text_box(s, 7.42, 5.98, 5.05, 0.5,
             "Mốc đối chứng V7: không dùng Audio, Lyrics 10% ở Content Cosine, 100% Song Text ở Two-Tower, RRF k = 60.",
             size=11, color=NAVY, bold=True, line_spacing=1.25)
    add_notes(s, "Chúng tôi đánh giá công bằng VieMuse 28k và V7 trên cùng 28.665 bài và cùng tập đích, báo cáo song song nhóm accuracy và beyond-accuracy kèm khoảng tin cậy paired bootstrap 95%.")

    # ------------------------------------------------------------------
    # Slide 11: Main Results (Table + retrieval.png)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "10 · Kết quả chính", "VieMuse 28k thắng có ý nghĩa thống kê trên cả 4 tập", 11)

    styled_table(s, 0.65, 1.48, 12.03, 2.75,
                 ["Tập đánh giá", "Mô hình", "N@10", "R@100", "HR@10", "ILD@10", "Cov@100", "Δ N@10 (KTC 95%)"],
                 [
                     ["Validation (341)", "V7", "0,3882", "59,76%", "78,89%", "0,3410", "55,81%", "—"],
                     ["Validation (341)", "VieMuse 28k", "0,4209", "59,60%", "81,82%", "0,3509", "56,22%", "+0,0327 [0,0183; 0,0475]"],
                     ["Test đầy đủ (158)", "V7", "0,3571", "59,36%", "74,05%", "0,3603", "31,53%", "—"],
                     ["Test đầy đủ (158)", "VieMuse 28k", "0,4185", "58,66%", "77,22%", "0,3718", "31,71%", "+0,0614 [0,0396; 0,0841]"],
                     ["Test J<0,8 (147)", "V7", "0,3427", "56,85%", "72,79%", "0,3591", "30,96%", "—"],
                     ["Test J<0,8 (147)", "VieMuse 28k", "0,3961", "56,39%", "75,51%", "0,3703", "31,12%", "+0,0534 [0,0316; 0,0769]"],
                     ["Fresh (205)", "V7", "0,4326", "60,22%", "86,34%", "0,3204", "42,22%", "—"],
                     ["Fresh (205)", "VieMuse 28k", "0,4477", "60,31%", "87,32%", "0,3282", "42,65%", "+0,0151 [0,0001; 0,0300]"],
                 ],
                 [1.95, 1.45, 0.98, 1.05, 1.05, 1.02, 1.08, 3.45], font_size=10.5, highlight_rows=(1, 3, 5, 7))

    add_pic_fit(s, ASSETS / "retrieval.png", 0.65, 4.42, 6.1, 2.48)

    card(s, 7.05, 4.48, 5.63, 2.38, accent=TEAL, fill=TEAL_LIGHT)
    text_box(s, 7.32, 4.70, 5.1, 0.38, "Điểm sáng nổi bật trên Fresh 205", size=15.5, color=NAVY, bold=True)
    bullets(s, 7.32, 5.16, 5.1, 1.55, [
        "Thắng V7 đồng thời cả 5/5 độ đo: N@10, R@100, HR@10, ILD@10 và Coverage@100.",
        "Đảo chiều trade-off giảm Recall@100 từng gặp ở bản 12k (-4,12 điểm % → +0,08 điểm %).",
        "KTC 95% của Δ NDCG@10 nằm hoàn toàn trên 0 trên cả 4 tập.",
    ], size=12, space_after=8)
    add_notes(s, "Đây là slide kết quả quan trọng nhất: mọi khoảng tin cậy 95% của NDCG@10 đều nằm trên 0, kể cả khi loại 11 playlist gần trùng Jaccard >= 0.8. Đặc biệt trên 205 playlist Fresh đóng băng, VieMuse 28k vượt V7 trên cả 5 độ đo.")

    # ------------------------------------------------------------------
    # Slide 12: Deep Insight — Ablation
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "11 · Phát hiện chuyên sâu", "Vì sao Content Cosine bỏ Audio/Lyrics nhưng Two-Tower vẫn giữ?", 12)

    rect(s, 0.65, 1.48, 12.03, 3.25, WHITE, border_color=BORDER, border_pt=0.8, rounded=True)
    add_pic_fit(s, ASSETS / "ablation.png", 0.85, 1.60, 11.63, 3.00)

    card(s, 0.65, 4.92, 5.82, 1.92, accent=BLUE)
    text_box(s, 0.92, 5.12, 5.3, 0.36, "Content Cosine (không học) → Chọn 0 / 0", size=14.5, color=NAVY, bold=True)
    text_box(s, 0.92, 5.52, 5.3, 1.15,
             "Raw Audio (28 chỉ số) và Lyrics trùng chủ đề làm pha loãng tín hiệu nghệ sĩ, thể loại và năm trong Song Text/Summary.\n→ Tắt Audio/Lyrics nâng Pipeline R@100 từ 58,30% lên 59,61% (+1,31 điểm %).",
             size=12, color=SLATE, line_spacing=1.32)

    card(s, 6.86, 4.92, 5.82, 1.92, accent=TEAL)
    text_box(s, 7.13, 5.12, 5.3, 0.36, "Two-Tower (có học) → Chọn 80 / 10 / 10 + mask", size=14.5, color=NAVY, bold=True)
    text_box(s, 7.13, 5.52, 5.3, 1.15,
             "Mạng neural học từ 70.549 cặp đồng xuất hiện/vòng để trích lọc tín hiệu hữu ích và triệt tiêu nhiễu.\n→ Thắng cả 7 bộ trọng số, vượt bản chỉ Song Text (+0,0076 N@10, +1,12 điểm % R@100).",
             size=12, color=SLATE, line_spacing=1.32)
    add_notes(s, "Phát hiện học thuật thú vị nhất của bài: cùng là Audio và Lyrics nhưng đưa thẳng vào phép cosine không học sẽ gây nhiễu, còn đưa qua mạng Two-Tower có huấn luyện kèm cờ mask lại giúp cải thiện rõ rệt.")

    # ------------------------------------------------------------------
    # Slide 13: MMR Accuracy-Diversity Trade-off
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "12 · Đa dạng hóa kết quả", "Đường đánh đổi NDCG@10 ↔ ILD@10 của MMR", 13)

    rect(s, 0.65, 1.55, 6.45, 4.95, WHITE, border_color=BORDER, border_pt=0.8, rounded=True)
    add_pic_fit(s, ASSETS / "diversity.png", 0.85, 1.75, 6.05, 4.55)

    text_box(s, 7.45, 1.55, 5.2, 0.4, "Phân tích hệ số λ (Validation 341)", size=15.5, color=NAVY, bold=True)
    styled_table(s, 7.45, 2.02, 5.23, 2.75,
                 ["λ", "NDCG@10", "Hit@10", "ILD@10"],
                 [
                     ["1,00 (tắt)", "0,4211", "81,52%", "0,3496"],
                     ["0,95", "0,4202", "81,52%", "0,3508"],
                     ["0,90 (chọn)", "0,4196", "81,82%", "0,3519"],
                     ["0,80", "0,4178", "81,82%", "0,3544"],
                     ["0,50", "0,4030", "81,52%", "0,3687"],
                 ],
                 [1.48, 1.25, 1.25, 1.25], font_size=11.5, highlight_rows=(2,))

    card(s, 7.45, 5.00, 5.23, 1.50, accent=ORANGE, fill=ORANGE_LIGHT)
    text_box(s, 7.72, 5.20, 4.7, 0.34, "Tại sao chọn λ = 0,90?", size=14, color=NAVY, bold=True)
    text_box(s, 7.72, 5.58, 4.7, 0.78,
             "Tăng ILD@10 (+0,0023), đạt đỉnh Hit@10 (81,82%), chỉ mất -0,0015 NDCG@10 và giữ nguyên Recall@100 (58,30%).",
             size=12, color=TEXT, line_spacing=1.28)
    add_notes(s, "MMR không nhằm tăng NDCG@10 hay Recall@100 mà là van chống lặp nội dung trong Top 10. Mức lambda = 0.90 là điểm cân bằng hợp lý cho giao diện hội thoại.")

    # ------------------------------------------------------------------
    # Slide 14: Web Demo & 30 Dialogue Scenarios
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "13 · Demo & Kiểm thử hội thoại", "Ứng dụng Web Local & kết quả 30/30 kịch bản", 14)

    dkpis = [
        ("30 / 30", "Kịch bản PASS", TEAL),
        ("40 lượt", "Tổng lượt kiểm thử", NAVY),
        ("25", "Lượt trả đủ gợi ý", BLUE),
        ("10 / 5", "Báo thiếu / Hỏi làm rõ", ORANGE),
    ]
    for i, (val, lbl, col) in enumerate(dkpis):
        xx = 0.65 + i * 3.06
        card(s, xx, 1.55, 2.85, 1.32, accent=col)
        text_box(s, xx + 0.15, 1.78, 2.55, 0.56, val, size=27, color=col, bold=True, align=PP_ALIGN.CENTER)
        text_box(s, xx + 0.15, 2.38, 2.55, 0.35, lbl, size=11.5, color=SLATE, align=PP_ALIGN.CENTER)

    card(s, 0.65, 3.22, 5.82, 3.30, accent=BLUE)
    text_box(s, 0.95, 3.48, 5.2, 0.4, "Kịch bản Demo trực tiếp (http://127.0.0.1:8765)", size=15, color=NAVY, bold=True)
    bullets(s, 0.95, 3.98, 5.2, 2.35, [
        ("Khởi động:", "python -X utf8 -B -m assistant.lab --open"),
        ("Lượt 1:", "“Bước Qua Nhau của Vũ.” → Nhận diện seed & gợi ý Top 10."),
        ("Lượt 2:", "“Chỉ 3 bài nhạc Việt, không remix” → Lọc Hard Constraints."),
        ("Lượt 3:", "“Cho thêm 3 bài giống vậy” → Không lặp bài đã hiển thị."),
    ], size=12.5, space_after=10)

    card(s, 6.86, 3.22, 5.82, 3.30, accent=TEAL)
    text_box(s, 7.16, 3.48, 5.2, 0.4, "Bảo chứng kỹ thuật & Kiểm thử tự động", size=15, color=NAVY, bold=True)
    bullets(s, 7.16, 3.98, 5.2, 2.35, [
        ("validate_zing_only:", "PASS — 28.665 bài, SHA-256 manifest khớp 100%."),
        ("recommendation/tests:", "45 / 45 unit tests PASS."),
        ("assistant/tests:", "123 tests PASS (1 skipped, 0 lỗi)."),
        ("An toàn đầu ra:", "0 ID bịa, 0 bài trùng trong lượt, 0 vi phạm ràng buộc cứng."),
    ], size=12.5, space_after=10)
    add_notes(s, "Ở bước này nhóm sẽ chạy demo trực tiếp trên trình duyệt tại http://127.0.0.1:8765. Toàn bộ 30 kịch bản hội thoại và 168 unit tests đều PASS sau khi chuyển sang VieMuse 28k.")

    # ------------------------------------------------------------------
    # Slide 15: Conclusion, Limitations & Future Work
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    header(s, "14 · Kết luận & Hướng phát triển", "Tổng kết VieMuse 28k & lộ trình tiếp theo", 15)

    cols = [
        ("Kết quả đạt được", TEAL, [
            "Giữ trọn 28.665 bài ZingMP3 theo cơ chế Missing-Modality.",
            "NDCG@10 tăng có ý nghĩa thống kê trên cả 4 tập (+0,0614 Test 158; +0,0151 Fresh 205).",
            "Thắng V7 cả 5/5 độ đo trên 205 Frozen Fresh playlists.",
            "Demo Web hội thoại ổn định, 30/30 kịch bản PASS.",
        ]),
        ("Giới hạn khách quan", ORANGE, [
            "Benchmark offline dựa trên playlist co-occurrence, chưa có điểm hài lòng trực tiếp từ người nghe.",
            "Thí điểm Mood dùng nhãn yếu trên 2 lớp chính (buồn, thư giãn) — chỉ mang tính phụ trợ.",
            "NLU quy tắc chưa bao quát hết diễn đạt ẩn dụ / tiếng lóng ngoài từ điển.",
        ]),
        ("Hướng phát triển", BLUE, [
            "Triển khai Blinded Human Evaluation Top-10 theo thang 0/1/2 (đã chuẩn bị sẵn ratings.csv).",
            "Thử nghiệm Learned Reranker (LightGBM / LambdaMART) phía sau RRF.",
            "Mở rộng NLU tiếng Việt bằng LLM có kiểm soát ràng buộc (constrained generation).",
        ]),
    ]
    for i, (t, col, pts) in enumerate(cols):
        xx = 0.65 + i * 4.10
        card(s, xx, 1.58, 3.84, 4.15, accent=col)
        text_box(s, xx + 0.24, 1.88, 3.36, 0.42, t, size=17, color=NAVY, bold=True)
        rect(s, xx + 0.24, 2.38, 1.4, 0.04, col)
        bullets(s, xx + 0.24, 2.58, 3.36, 2.95, pts, size=12.5, space_after=11)

    rect(s, 0.65, 5.98, 12.03, 0.85, NAVY, rounded=True)
    text_box(s, 0.9, 6.14, 11.53, 0.55,
             "Cảm ơn thầy/cô và các bạn đã lắng nghe!  ·  GitHub: jerryST1204/DS300-Nhom11 (nhánh main · commit 4ffde21)",
             size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_notes(s, "Cảm ơn thầy/cô và các bạn đã lắng nghe. Toàn bộ mã nguồn, dữ liệu đã kiểm chứng và kết quả khóa nằm trên nhánh main của kho DS300-Nhom11. Nhóm rất mong nhận được câu hỏi và góp ý.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()

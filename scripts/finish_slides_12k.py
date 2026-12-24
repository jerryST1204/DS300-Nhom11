"""Update research context and the latest locked evaluation in the existing deck."""
from pathlib import Path
from pptx import Presentation

PATH = Path('reports/slides/Seminar_TienDo.pptx')


def main():
    p = Presentation(PATH)
    updates = {
        4: ['Garg và cộng sự, 2026 · Khuyến nghị nhạc hội thoại đa phương thức.',
            'Doh và cộng sự, 2025 · TALKPLAY kết hợp nhiều nguồn dữ liệu.',
            'Bendada và cộng sự, 2023 · Automatic Playlist Continuation.'],
        5: ['Garg, Jain và Fazekas · arXiv:2608.23484.',
            'Truy xuất nhiều nguồn, hợp nhất thứ hạng và lọc kết quả.',
            'Bản arXiv dài 6 trang. Nhóm đối chiếu thêm SIGIR 2023 và CVPR 2024.'],
        12: ['53 truy vấn Test trong danh mục 12k.',
             'NDCG@10 · V7 0,4066 · VieMuse 0,4536',
             'Recall@100 · V7 67,36% · VieMuse 63,23%'],
        13: ['160 playlist mới từ ZingMP3 sau khi lọc.',
             'NDCG@10 · V7 0,4011 · VieMuse 0,4250',
             'Recall@100 · V7 69,03% · VieMuse 67,71%'],
        14: ['Chọn bài mẫu → yêu cầu nhạc Việt → xin thêm bài không trùng.',
             'Kiểm tra điều kiện và lý do gợi ý trên giao diện.',
             'Bảy lượt trả gợi ý, một lượt hỏi lại trong kiểm thử.'],
        15: ['VieMuse kết hợp cộng tác và đặc trưng Audio, Lyrics.',
             'NDCG tăng, Recall giảm trên hai tập đánh giá.',
             'Cần chấm mức phù hợp bởi người nghe.'],
    }
    for n, values in updates.items():
        for shape, value in zip(list(p.slides[n-1].shapes)[2:5], values):
            para = shape.text_frame.paragraphs[0]
            if para.runs:
                para.runs[0].text = value
                for run in para.runs[1:]:
                    run.text = ''
            else:
                para.text = value
    p.save(PATH)


if __name__ == '__main__':
    main()

from pptx import Presentation
from pathlib import Path

def main():
    path=Path('reports/slides/Seminar_TienDo.pptx')
    backup=path.with_name('Seminar_TienDo_V7.pptx')
    if not backup.exists(): backup.write_bytes(path.read_bytes())
    p=Presentation(backup)
    changes={
      8:['12.728 bài có cả Audio và Lyrics.', '2.702 playlist Train · 42.050 lượt bài.',
         '76 truy vấn Validation và 53 Test đủ điều kiện.'],
      9:['Thu thập → chuẩn hóa ID → ghép đặc trưng.',
         'Lọc danh mục có cả Audio và Lyrics.',
         'Chia theo playlist, kiểm tra trùng nội dung.'],
      10:['1. NLU và bộ nhớ phiên hiểu yêu cầu.',
          '2. Item-KNN, ALS, Content Cosine và Two-Tower 80/10/10.',
          '3. RRF, MMR và lọc theo phiên.'],
      11:['Item-KNN và Implicit ALS học từ đồng xuất hiện.',
          'Content Cosine dùng văn bản, lời và âm thanh.',
          'Two-Tower dùng Song Text 80%, Audio 10%, Lyrics 10%.'],
      12:['53 truy vấn Test trong danh mục 12k.',
          'NDCG@10 · V7 0,4066 · VieMuse 0,4536',
          'Recall@100 · V7 67,36% · VieMuse 63,23%'],
      13:['Lọc bài mẫu, bài đã hiện và điều kiện bắt buộc.',
          'Playlist biểu thị đồng xuất hiện. Test đã được khảo sát.',
          'Một cặp Train/Test gần trùng sau khi lọc.'],
      14:['Chọn bài mẫu → yêu cầu nhạc Việt → xin thêm bài không trùng.',
          'Kiểm tra điều kiện và lý do gợi ý trên giao diện.',
          'Tiếp theo · kiểm tra nguồn mới và chấm người nghe.'],
      15:['VieMuse kết hợp cộng tác và đặc trưng Audio, Lyrics.',
          'NDCG@10 tăng, Recall@100 giảm so với V7 cùng danh mục.',
          'Hướng tiếp theo · đánh giá độc lập và chấm người nghe.']}
    for n,values in changes.items():
        for i,value in enumerate(values,2):
            frame=p.slides[n-1].shapes[i].text_frame
            paragraph=frame.paragraphs[0]
            if paragraph.runs:
                paragraph.runs[0].text=value
                for run in paragraph.runs[1:]: run.text=''
            else: paragraph.text=value
    p.save(path)
if __name__=='__main__': main()

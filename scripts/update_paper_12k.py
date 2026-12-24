"""Update the paper with the frozen 12k experiments."""
from pathlib import Path
import json

P=Path('reports/paper')
def read(p): return (P/p).read_text(encoding='utf8')
def write(p,s): (P/p).write_text(s,encoding='utf8')
def section(s,start,end,replacement):
    a=s.index(start); b=s.index(end,a)
    return s[:a]+replacement+'\n\n'+s[b:]

def main():
    main=read('main.tex')
    main=section(main,r'\begin{abstract}',r'\noindent',r'''\begin{abstract}
Nghiên cứu xây dựng VieMuse, hệ khuyến nghị nhạc Việt nhận yêu cầu qua hội thoại tiếng Việt. Danh mục chính gồm 12.728 bài có đặc trưng âm thanh và vector lời. Hệ thống kết hợp Item-KNN, Implicit ALS, Content Cosine và Two-Tower qua Reciprocal Rank Fusion, sau đó áp dụng Maximal Marginal Relevance và bộ lọc hội thoại. Trên 53 truy vấn kiểm tra đủ điều kiện, hệ thống đạt NDCG@10 0,4536 và Recall@100 63,23\%. Khi giới hạn cùng danh mục và đáp án, V7 đạt 0,4066 và 67,36\% tương ứng. Kết quả thể hiện sự đánh đổi giữa thứ hạng đầu và khả năng thu hồi. Tập kiểm tra đã được khảo sát trước đây và danh sách phát chưa cung cấp điểm hài lòng của người nghe.
\end{abstract}''')
    main=main.replace('Hệ thống khuyến nghị nhạc Việt theo hội thoại kết hợp lọc cộng tác và đặc trưng nội dung','VieMuse: Hệ thống khuyến nghị nhạc Việt theo hội thoại kết hợp đặc trưng âm thanh và lời')
    write('main.tex',main)
    m=read('methods.tex')
    m=section(m,r'\section{Dữ liệu}',r'\section{Phương pháp}',r'''\section{Dữ liệu}
\subsection{Danh mục và danh sách phát}
VieMuse sử dụng 12.728 bài có cả Audio Features và Lyrics Embedding, chọn từ 28.665 bài ZingMP3. Danh mục gốc có 22.267 bài có Audio và 14.594 bài có Lyrics. Các mã bài được căn chỉnh với hàng vector và cột ma trận tương tác. Việc chọn tập giao làm giảm số bài có thể gợi ý.

Nhóm giữ cách chia theo mã playlist và lọc các cột ngoài danh mục. Tập Train còn 2.702 playlist có ít nhất hai bài, với 42.050 lượt bài. Validation và Test còn 317 và 152 playlist có ít nhất một bài. Các truy vấn xếp hạng chỉ giữ trường hợp cả ba bài mẫu nằm trong danh mục và có ít nhất một bài đích hợp lệ. Theo quy tắc này có 76 truy vấn Validation và 53 truy vấn Test. Ma trận $R_{pi}$ bằng 1 khi bài $i$ xuất hiện trong playlist $p$. Playlist biểu thị quan hệ đồng xuất hiện, chưa cung cấp lịch sử nghe cá nhân.

\subsection{Đặc trưng}
Song Text biểu diễn tên bài và nghệ sĩ, Metadata Summary bổ sung thể loại và năm công bố. Lyrics Embedding biểu diễn văn bản lời bài hát. Các vector văn bản sử dụng BGE-M3. Audio Features gồm tempo, 12 hệ số chroma, 13 hệ số MFCC, trọng tâm phổ và tỷ lệ đổi dấu. Đặc trưng số được chuẩn hóa theo thống kê Train trong quy trình ghép dữ liệu. Danh mục được chọn có đầy đủ Audio và Lyrics cho từng bài.''')
    m=section(m,'Trọng số mặc định của Song Text',r'\begin{equation}',r'''Trọng số của Song Text, Metadata Summary, Lyrics và Audio trong Content Cosine lần lượt là 0,45, 0,45, 0,05 và 0,05.''')
    m=m.replace('Two-Tower học hai phép chiếu từ Song Text sang không gian 64 chiều.','Two-Tower học hai phép chiếu từ Song Text, Audio và Lyrics sang không gian 64 chiều. Mỗi khối vector được chuẩn hóa và nhân với căn bậc hai của trọng số 0,80, 0,10 và 0,10 tương ứng. Các khối được nối trước khi đưa vào hai nhánh.')
    m=m.replace('Hệ thống dùng $k=60$','Hệ thống dùng $k=10$')
    write('methods.tex',m)
    r=json.loads(Path('reports/experiment_12k/ranking.json').read_text())['splits']['test']['metrics']
    rows=[]
    for name,v in r.items():
        rows.append(f"{name} & {v['recall100']*100:.2f}\\% & {v['recall10']*100:.2f}\\% & {v['ndcg10']:.4f} & {v['hit10']*100:.2f}\\% \\\\".replace('.',','))
    table='\n'.join(rows)
    exp=r'''\section{Thực nghiệm}
\subsection{Thiết lập thực nghiệm}
Mỗi truy vấn dùng ba bài mẫu và các bài còn lại làm đích. Mọi phương pháp dùng cùng 53 truy vấn Test có đủ bài mẫu trong 12.728 bài và chỉ chấm các đích thuộc danh mục này. Các bài mẫu bị loại khỏi kết quả. Việc chọn cấu hình dựa trên Validation. Test đã được khảo sát trong các lần nghiên cứu trước nên kết quả có tính thăm dò.

\subsection{Phương pháp và độ đo}
Nhóm đối sánh Most Popular, Item-KNN, Implicit ALS, Content Cosine, Two-Tower, Reciprocal Rank Fusion và RRF kết hợp MMR. NDCG@10 đo thứ hạng của bài đích trong mười vị trí đầu. Recall@100 là tỷ lệ bài đích được tìm thấy trong 100 vị trí. Hit@10 ghi nhận truy vấn có ít nhất một bài đích trong mười vị trí đầu. Coverage@100 chia số bài khác nhau được đề xuất cho kích thước danh mục. Các độ đo được tính theo truy vấn rồi lấy trung bình, ngoại trừ Coverage được tính trên hợp các danh sách.

\section{Kết quả và thảo luận thực nghiệm}
\subsection{Ranking Comparison}
\begin{table}[t]
\centering
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Phương pháp & R@100 & R@10 & N@10 & HR@10 \\
\midrule
'''+table+r'''
\bottomrule
\end{tabular}}
\caption{Kết quả trên 53 truy vấn Test trong danh mục 12.728 bài.}
\label{tab:results}
\end{table}

RRF kết hợp MMR đạt NDCG@10 0,4536 và Recall@100 63,23\%. Coverage@100 đạt 24,12\%. So với V7 được giới hạn cùng ứng viên và đích, NDCG tăng từ 0,4066 lên 0,4536, trong khi Recall giảm từ 67,36\% xuống 63,23\%. Khoảng bootstrap ghép cặp 95\% của chênh lệch NDCG là $[0{,}0142;0{,}0805]$. Kết quả chịu ảnh hưởng của việc đã khảo sát Test trước đây.

\subsection{Ablation Study}
Trên 76 truy vấn Validation, khi giữ Two-Tower 80/10/10, NDCG@10 của hệ thống đạt 0,3255 khi bỏ Audio và Lyrics khỏi Content Cosine. Thêm riêng Lyrics 5\% đạt 0,3253, thêm Audio 5\% đạt 0,3314 và thêm cả hai đạt 0,3329. Phép thử đo đóng góp ở nhánh Content Cosine. Two-Tower vẫn sử dụng cả ba nguồn trong mọi cấu hình.

\subsection{Cold-start Evaluation}
Nhóm phân chia đích theo số playlist Train chứa bài. Với các nhóm 0, 1--2, 3--9 và từ 10 trở lên, Recall@100 lần lượt đạt 32,00\%, 35,61\%, 54,34\% và 66,68\%. Nhóm 0 chỉ có 5 truy vấn, nên kết quả có độ bất định cao.

\subsection{Conversational Evaluation}
Sáu kịch bản Web gồm tám lượt được kiểm tra theo điều kiện metadata. Bảy lượt trả gợi ý và một lượt yêu cầu làm rõ câu hát. Trên 7 truy vấn NhacCuaTui và 11 truy vấn Apple còn đủ điều kiện, bộ lọc đa dạng nghệ sĩ có thể làm giảm NDCG. Mẫu nhỏ giới hạn khả năng khái quát.

\subsection{Mood Evaluation and Semantic Relevance}
Thí điểm Mood dùng nhãn yếu từ tên playlist. Kết quả phân loại riêng chưa xác nhận chất lượng cảm xúc cho toàn bộ tám nhãn. Các phiếu chấm Mood hiện có hỗ trợ kiểm tra nhãn, trong khi mức phù hợp của danh sách gợi ý theo câu hỏi cần một phép chấm mù riêng. Chưa có điểm người nghe độc lập cho phép so sánh toàn hệ thống.

\subsection{Phân tích lỗi và hạn chế}
Hai tập không trùng mã playlist. Kiểm tra Jaccard sau lọc phát hiện một cặp Train/Test có độ tương đồng 0,905. Kết quả này cho thấy cần kiểm tra thêm khi lọc danh mục làm các playlist trở nên giống nhau. Việc chọn tập con cũng loại nhiều truy vấn và bài đích, nên điểm chỉ mô tả phạm vi 12k. Các kết quả chi tiết và đối chứng được lưu trong thư mục thực nghiệm.'''
    write('experimental_sections.tex',exp)
    write('conclusion.tex',r'''\section{Thảo luận}
VieMuse kết hợp tín hiệu cộng tác với Audio và Lyrics để xếp hạng nhạc. Trên tập truy vấn đủ điều kiện, hệ thống cải thiện NDCG@10 so với V7 bị giới hạn cùng danh mục, đồng thời giảm Recall@100. Điều chỉnh trọng số RRF trên Validation chưa tìm được phương án tăng Recall mà giữ nguyên NDCG.

Danh sách phát cung cấp tín hiệu đồng xuất hiện. Mức phù hợp với người nghe cần được kiểm chứng bằng đánh giá mù theo câu hỏi. Một tập playlist mới được khóa trước khi điều chỉnh sẽ giúp kiểm tra khả năng tổng quát. Việc chọn 12.728 bài cũng giới hạn độ phủ danh mục.''')
if __name__=='__main__': main()

import json,csv,sys,shutil,hashlib,zipfile,collections
from pathlib import Path
sys.path.insert(0,'v2')
import split
from prepare import B,readj,readc
ROOT=Path('v4')
OUT=ROOT/'release'
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 # prepare.py --save must have been run after collection
 rows=readj(ROOT/'playlists.jsonl')
 qs=readj(ROOT/'queries.jsonl')
 tracks=readc(B/'data/processed/tracks.csv')
 idx={t['track_id']:i for i,t in enumerate(tracks)}
 OUT.mkdir(exist_ok=True)
 shutil.copytree(B/'data',OUT/'data',dirs_exist_ok=True,ignore=shutil.ignore_patterns('splits','manifest.json','playlists.jsonl'))
 (OUT/'data/processed').mkdir(exist_ok=True)
 with (OUT/'data/processed/playlists.jsonl').open('w',encoding='utf8') as f:
  for r in rows:print(json.dumps(r,ensure_ascii=False),file=f)
 shutil.copytree(B/'reports',OUT/'reports/v2',dirs_exist_ok=True)
 shutil.copyfile(B/'reports/review_191.csv',OUT/'reports/review_191.csv')
 metrics=[split.project(rows,qs,idx,k,OUT/'data/splits'/('full' if k==0 else f'kcore/k{k}')) for k in (0,2,3,5)]
 selected=max(metrics[1:],key=lambda x:(x['validation_recall100'],x['items_train']))['k']
 dump(OUT/'data/splits/kcore/selected.json',dict(k=selected,criterion='fixed validation Recall@100, weighted playlist overlap'))
 stats=json.loads((ROOT/'stats.json').read_text(encoding='utf8'))
 old=json.loads((B/'reports/stats.json').read_text(encoding='utf8'))
 from warm import create
 warm=create(rows,qs,idx,OUT/'data/splits/warm')
 stats.update(metrics=metrics,selected=selected,warm=warm)
 dump(OUT/'reports/stats.json',stats)
 def pct(a,b):return a/b
 singles=stats['singletons']/stats['interactive'];cold=stats['cold']['unseen']/stats['cold']['total']
 md=f"""# Dataset V4 · Kết quả tăng độ phủ

Danh mục cố định theo V2 gồm {stats['catalog']:,} bài. Bổ sung {stats['added']:,} playlist Zing công khai, chia theo mã playlist vào train/val/test, chỉ giữ bài đã có trong danh mục. Playlist nguồn có ít nhất 5 bài, cho phép giữ 3 bài khớp danh mục trong bản chiếu. Các truy vấn chính cần ít nhất 4 bài. Không tạo lượt nghe giả. Vẫn giữ nguyên 200 playlist validation và 200 playlist test của V2, cùng các bài đầu vào và đích.

| Chỉ số | V2 | V4 |
|---|---:|---:|
| Playlist | {old['playlists']} | {stats['playlists']} |
| Cặp playlist–bài | {old['pairs']} | {stats['pairs']} |
| Bài chỉ xuất hiện một lần / bài có tương tác | 18803/28665 (65,6%) | {stats['singletons']}/{stats['interactive']} ({singles:.2%}) |
| Lượt đích chưa có trong train trên test V2 | 1850/5054 (36,6%) | {stats['cold']['unseen']}/{stats['cold']['total']} ({cold:.2%}) |

Mục tiêu dưới 40% và dưới 30% tương ứng. Kết quả {'đạt cả hai mục tiêu trên phạm vi danh mục cố định' if singles<.4 and cold<.3 else 'chưa đạt đủ hai mục tiêu trên phạm vi danh mục cố định'}.

## Phạm vi và giới hạn

So với V3 (14.451/28.665 = 50,41%), V4 cho phép giữ playlist nguồn có ít nhất 3 bài khớp danh mục. Việc này bổ sung cặp có thật từ các playlist trước đây bị loại.

Đã đọc {stats['raw']} playlist bổ sung, trong đó {stats['added']} được giữ. Có {stats['new_ids_outside_catalog']} ID khác ngoài danh mục V2. Các ID này được lưu trong bản thu thập và không tính vào chỉ số danh mục cố định. Có {stats['excluded']} playlist bị loại. Bỏ playlist gần trùng khi Jaccard từ 0,9 trên danh mục cố định với playlist đã giữ. Playlist bổ sung được chia bằng hàm băm ID, 80% train, 10% validation, 10% test. Test mới bổ sung còn {stats['fresh_cold']['unseen']}/{stats['fresh_cold']['total']} lượt đích chưa có trong train. Toàn bộ test gồm {stats['all_test_cold']['unseen']}/{stats['all_test_cold']['total']} lượt chưa có trong train. Bản thu thập và thứ tự nguồn ở thư mục nguồn v3 của workspace.

Đây là đánh giá trên danh mục cố định và test kế thừa V2. Hàng đợi thu thập ban đầu ưu tiên nghệ sĩ dựa trên tần suất tổng hợp của V2, có bao gồm val/test. Vì vậy kết quả mang tính chẩn đoán, chưa phải phép đánh giá độc lập hoàn toàn. Cần tập test mới thu độc lập nếu dùng để kết luận khả năng tổng quát hóa. Playlist biên tập là ngữ cảnh đồng xuất hiện, không phải lịch sử nghe cá nhân. Nhãn ngôn ngữ và vector kế thừa V2 vẫn có giới hạn như báo cáo V2.

## Tập Warm cho lọc cộng tác

Chọn bài có ít nhất 2 playlist trong train V4, giữ nguyên các cột ID. Có {warm['items']} bài, tỷ lệ singleton và cold trên tập được chiếu đều bằng 0 theo cách chọn. Trong {warm['original_targets'].get('test',0)} lượt đích test Full, {warm['retained_targets_in_usable_queries'].get('test',0)} lượt còn dùng được trong truy vấn có đầu vào Warm. Các lượt còn lại không được tính vào điểm Warm. Khi báo cáo cần ghi độ phủ này và đánh giá Full riêng. Dữ liệu tại data/splits/warm.

## Dữ liệu cho TV2

Dùng Full làm thí nghiệm chính. K-core chỉ tính từ train, xem bảng bên dưới. Độ phủ truy vấn giảm khi lọc. Recall tham chiếu dùng cùng tập validation Full và cho truy vấn không tính được điểm 0.

| Tập | Bài train | Cặp train | Truy vấn test dùng được | Recall@100 validation |
|---|---:|---:|---:|---:|
"""
 for m in metrics:md+=f"| {m['k'] or 'Full'} | {m['items_train']} | {m['train']['pairs']} | {m['query_counts'].get('test',0)} | {m['validation_recall100']:.4%} |\n"
 md+=f"\nK-core được chọn theo validation là k={selected}. Xem data/splits để dùng ma trận và truy vấn.\n"
 (OUT/'reports/EDA.md').write_text(md,encoding='utf8')
 (OUT/'README.md').write_text("""# DS300 · Bàn giao V4

Đọc reports/EDA.md để xem mục tiêu, mẫu số và giới hạn. Dữ liệu V2 gốc và báo cáo nằm trong reports/v2. Bản V4 giữ danh mục, vector và test V2, bổ sung playlist thật và chia tập bằng mã playlist.

Cài numpy và scipy. Chạy python -B validate.py, python -B validate_warm.py và python -B load_v2.py. TV2 dùng load_catalog(), load_split() cho Full, load_split('selected') cho K-core, load_split('warm') cho Warm. Hàng vector và cột ma trận theo song_id. Chỉ huấn luyện trên train. TV4 dùng page_url và masks của vector. Kết quả test là chẩn đoán do cách chọn nguồn có sử dụng thống kê tổng hợp V2.\n""",encoding='utf8')
 (OUT/'source').mkdir(exist_ok=True)
 for name in ['collect.py','prepare.py','build.py','warm.py','validate_warm.py','queue.jsonl','extra_queue.jsonl','sample_queue.jsonl','remaining_queue.jsonl','queries.jsonl','collected.jsonl','stats.json']:
  shutil.copyfile(ROOT/name,OUT/'source'/name)
 shutil.copyfile(ROOT/'validate_warm.py',OUT/'validate_warm.py')
 for name in ['validate.py','load_v2.py','requirements.txt']:
  shutil.copyfile(ROOT/name,OUT/name) if name=='validate.py' else shutil.copyfile(B/name,OUT/name) if name=='load_v2.py' else shutil.copyfile('requirements.txt',OUT/name)
 loader=OUT/'load_v2.py'
 loader.write_text(loader.read_text(encoding='utf8').replace('if k == "selected":','if k == "selected":').replace('if k not in (0, 2, 3, 5):','if k not in (0, 2, 3, 5, "warm"):').replace('else f"kcore/k{k}"','else "warm" if k == "warm" else f"kcore/k{k}"'),encoding='utf8')
 dump(OUT/'data/manifest.json',dict(version=3,model='bge-m3',seed=42,catalog=len(tracks),sha256={p.relative_to(OUT).as_posix():sha(p) for p in (OUT/'data').rglob('*') if p.is_file() and p.name!='manifest.json'}))
 sys.path.insert(0,str(ROOT.resolve()))
 import validate
 validate.check(OUT)
 import validate_warm
 validate_warm.check(OUT)
 with zipfile.ZipFile('TV1-handoff-v4.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
  for p in OUT.rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(OUT))
 with zipfile.ZipFile('TV1-handoff-v4.zip') as z:assert z.testzip() is None
if __name__=='__main__':main()

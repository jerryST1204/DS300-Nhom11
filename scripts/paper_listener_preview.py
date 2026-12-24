import json,csv,random
from pathlib import Path
from assistant.lab import engine
p=Path('reports/paper_preview')
e=engine()
questions={
'Mood':['Nhạc buồn','Nhạc vui vẻ','Nhạc sôi động','Nhạc hoài niệm','Nhạc nhẹ nhàng'],
'Context':['Nhạc để học bài','Nhạc để tập gym','Nhạc để ngủ','Nhạc cho buổi tiệc','Nhạc khi trời mưa'],
'Lyrics':['Nhạc nói về '+s for s in ['tình yêu đơn phương','tuổi trẻ','gia đình','nỗi nhớ quê hương','hai người yêu xa']],
'Combined':['Nhạc buồn rap','Nhạc Việt thư giãn để học bài','Nhạc Việt nói về chia tay','Nhạc tiếng Anh sôi động','Nhạc Việt sau 2020 để chạy bộ, tránh rap']}
rows=[]
with (p/'listener.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 w.writerow(['ID','Nhóm','Yêu cầu','Mã bài','Tên bài','Nghệ sĩ','Link','Điểm 0–2','Ghi chú'])
 for group,qs in questions.items():
  for q in qs:
   r=e.reply(e.session(),q)
   items=r['items'][:5]
   i=len(rows)+1
   rows.append(dict(id=i,group=group,text=q,status=r['status'],message=r['message'],hard=r['hard_constraints'],soft=r['soft_preferences'],ids=[x['track_id'] for x in items]))
   random.Random(i).shuffle(items)
   for x in items:w.writerow([i,group,q,x['track_id'],x['title'],x['artist'],x['zing_url'],'',''])
print([(r['text'],r['message']) for r in rows if len(r['ids'])<5])
(p/'web.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')

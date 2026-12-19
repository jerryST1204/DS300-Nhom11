import sys,json,time,threading,requests,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,'v2')
import collect,mobile
lock=threading.Lock()
last=[0.]
def fetch(url):
 with lock:
  wait=max(0,.4-(time.monotonic()-last[0]))
  if wait:time.sleep(wait)
  last[0]=time.monotonic()
 r=requests.get(url,timeout=18)
 if r.status_code in (403,429):raise PermissionError(str(r.status_code))
 r.raise_for_status()
 return r
out=Path('v4/collected.jsonl')
seen={x['url'] for x in map(json.loads,out.open(encoding='utf8'))} if out.exists() else set()
queue=[x for x in map(json.loads,open(sys.argv[1] if len(sys.argv)>1 else 'v4/queue.jsonl',encoding='utf8')) if x['url'] not in seen]
def run(q):
 try:
  r=fetch(q['url'])
  p=collect.parse(r.content.decode('utf8'),q['url'])
  if not p:return None
  if 'Việt Nam' not in p['genre'] and 'V-Pop' not in p['genre']:return None
  if len(p['tracks'])>=19:
   r=fetch(q['url'].replace('zingmp3.vn','m.zingmp3.vn'))
   m=mobile.parse(p,r)
   if m['accepted']:p['tracks']+= [t for t in m['tracks'] if t['track_id'] not in {x['track_id'] for x in p['tracks']}]
  return p
 except PermissionError:raise
 except (requests.RequestException,ValueError,KeyError,TypeError):return None
with out.open('a',encoding='utf8') as f,ThreadPoolExecutor(max_workers=3) as pool:
 futures=[pool.submit(run,q) for q in queue]
 for n,future in enumerate(as_completed(futures),1):
  try:p=future.result()
  except PermissionError:
   pool.shutdown(wait=False,cancel_futures=True);raise
  if p:print(json.dumps(p,ensure_ascii=False),file=f,flush=True)
  if n%100==0:print(n,len(queue),flush=True)

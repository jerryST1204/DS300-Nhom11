import csv,json,sys,unicodedata
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from load_data import BASE,AUDIO_COLUMNS
import numpy as np

def read(path):
    with open(path, encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(path,fields,rows):
    with open(path,"w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n",extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def clean(s):
    return " ".join(unicodedata.normalize("NFC",s).casefold().split())

tracks={r["track_id"]:r for r in read(BASE/"processed/tracks.csv")}
aliases={r["original_id"]:r["canonical_id"] for r in read(BASE/"processed/aliases.csv")}
resolved={r["id"]:r["canonical"] for r in map(json.loads,open(".work/audio_ids.jsonl"))}
rows=read(sys.argv[1])
assert len(rows)==len({r['zing_song_id'] for r in rows})
assert set(resolved)>={r["zing_song_id"] for r in rows if r["status"]=="success"}
groups=defaultdict(list)
for r in rows:
    key=r["zing_song_id"]
    canonical=resolved.get(key,"")
    t=aliases.get(canonical,canonical)
    r["canonical_id"]=canonical
    r["track_id"]=t if t in tracks else ""
    if r["status"]!="success":r["reason"]="extraction_failed"
    elif not canonical:r["reason"]="unresolved"
    elif t not in tracks:r["reason"]="outside_catalog"
    elif clean(r["zing_title"])!=clean(tracks[t]["title"]):r["reason"]="title_conflict"
    elif tracks[t]["duration"] and abs(float(tracks[t]["duration"])-float(r["duration_seconds"]))>3:r["reason"]="duration_conflict"
    else:
        x=np.array([r[k] for k in AUDIO_COLUMNS],float)
        assert np.isfinite(x).all() and x.any() and r['sample_rate']=='22050'
        groups[t].append(r)
for t,group in groups.items():
    group.sort(key=lambda r:r["canonical_id"]!=t)
    for j,r in enumerate(group):r["reason"]="duplicate" if j else "matched"
ok=[r for r in rows if r["reason"]=="matched"]
print(Counter(r["reason"] for r in rows))
write(BASE/"processed/audio_ids.csv",["zing_song_id","canonical_id","track_id"],ok)
write("source/audio.csv",["zing_song_id","status","duration_seconds","sample_rate",*AUDIO_COLUMNS],ok)
write("reports/review/audio_excluded.csv",["zing_song_id","canonical_id","track_id","zing_title","reason"],[r for r in rows if r["reason"]!="matched"])

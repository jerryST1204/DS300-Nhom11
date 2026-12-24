"""Create a blind, enriched listening sample for rare Mood labels."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

from scripts.evaluate_listen100 import BASE, read


def main():
    audit = BASE/'audit'
    used = {r['track_id'] for r in read(audit/'listen100_template.csv')}
    candidates = [r for r in read(BASE/'calibration/tracks.csv') if r['track_id'] not in used]
    tracks = {r['track_id']:r for r in read(Path('.work/audio_lyrics_subset/tracks.csv'))}
    names = ['Căng thẳng','Trang nghiêm','Thư giãn']
    cols = ['tense','solemn','calm']
    chosen, artists, counts = [], Counter(), Counter()
    def tie(r):
        return hashlib.sha256(r['track_id'].encode()).hexdigest()
    for name, col in zip(names, cols):
        ordered = sorted(candidates, key=lambda r:(-float(r[col]),tie(r)))
        for r in ordered:
            artist = r['artist'].split(',')[0].casefold()
            if r['track_id'] in used or artists[artist] >= 2:
                continue
            chosen.append(r)
            used.add(r['track_id'])
            artists[artist] += 1
            counts[name] += 1
            if counts[name] == 25:
                break
    for r in sorted(candidates,key=tie):
        artist = r['artist'].split(',')[0].casefold()
        if len(chosen) >= 100:
            break
        if r['track_id'] not in used and artists[artist] < 2:
            chosen.append(r)
            used.add(r['track_id'])
            artists[artist] += 1
    assert len(chosen) == 100
    out = audit/'listen_targeted100.csv'
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['track_id','title','artist','url','labels','uncertain'])
        for r in sorted(chosen,key=tie):
            w.writerow([r['track_id'],r['title'],r['artist'],tracks[r['track_id']]['page_url'],'',''])
    print(out, dict(counts))


if __name__ == '__main__':
    main()

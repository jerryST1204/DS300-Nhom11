"""Local Mood annotation UI. Run: python -m scripts.mood_lab --open"""
import argparse
import csv
import json
import random
import sqlite3
import webbrowser
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scripts.predict_mood_zero_shot import LABELS

ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / ".work/audio_lyrics_subset"
MOOD = ROOT / ".work/mood_fusion"
DB = ROOT / ".work/mood_reviews/reviews.sqlite"


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS reviews (
        reviewer TEXT NOT NULL, track_id TEXT NOT NULL, labels TEXT NOT NULL,
        uncertain INTEGER NOT NULL, note TEXT NOT NULL, updated TEXT NOT NULL,
        PRIMARY KEY(reviewer,track_id))""")
    return db


def load():
    ids = json.loads((SUBSET/"track_ids.json").read_text(encoding="utf8"))
    with (SUBSET/"tracks.csv").open(encoding="utf8", newline="") as f:
        tracks = list(csv.DictReader(f))
    key=json.loads((ROOT/'reports/audio_mood_experiments/fusion.json').read_text())['selected']
    scores=np.load(MOOD/(key+'.npy'),mmap_mode='r')
    Handler.ratio=int(key.split('_')[1])
    Handler.parts={name:np.load(MOOD/f'audio_{w}.npy',mmap_mode='r') for name,w in [('Audio',100),('Lyrics',0)]}
    if ids != [r["track_id"] for r in tracks] or ids != json.loads((MOOD/"track_ids.json").read_text(encoding="utf8")) or scores.shape != (len(ids), 8):
        raise ValueError("Dataset alignment mismatch")
    return {r["track_id"]: r for r in tracks}, scores, {t:i for i,t in enumerate(ids)}


def reviewer_name(value):
    if not isinstance(value,str) or not 1 <= len(value.strip()) <= 40 or not all(c.isalnum() or c in " _-" for c in value.strip()):
        raise ValueError("Tên người chấm cần 1–40 ký tự chữ, số, dấu cách, _ hoặc -.")
    return value.strip()


def safe_url(url):
    u = urlsplit(url)
    return url if u.scheme == "https" and u.hostname in ("zingmp3.vn", "m.zingmp3.vn") else ""


class Handler(BaseHTTPRequestHandler):
    tracks, scores, index = {}, None, {}

    def send(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if mime.startswith("text/csv"):
            self.send_header("Content-Disposition", 'attachment; filename="mood_reviews.csv"')
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, value, status=200):
        self.send(status,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8")

    def do_GET(self):
        try:
            u = urlsplit(self.path)
            if u.path == "/":
                self.send(200,Path(__file__).with_suffix(".html").read_bytes(),"text/html; charset=utf-8")
                return
            q = parse_qs(u.query)
            reviewer = reviewer_name(q.get("reviewer",[""])[0])
            with closing(connect()) as db:
                saved = {r[0]:dict(labels=json.loads(r[1]),uncertain=bool(r[2]),note=r[3])
                         for r in db.execute("SELECT track_id,labels,uncertain,note FROM reviews WHERE reviewer=?",(reviewer,))}
            if u.path == "/api/list":
                # Same deterministic order for each reviewer; no prediction or other reviewers' labels.
                ids = list(self.tracks)
                random.Random(42).shuffle(ids)
                self.reply(dict(ids=ids, reviewed=list(saved), labels={k:v[0] for k,v in LABELS.items()}))
            elif u.path == "/api/track":
                code = q.get("id",[""])[0]
                row = self.tracks[code]
                result = dict(track={**row,"page_url":safe_url(row.get("page_url",""))}, review=saved.get(code))
                # Reveal model scores only after this reviewer has submitted a judgment.
                if code in saved:
                    result["audio_weight"]=self.ratio
                    result["parts"]={k:dict(zip(LABELS,map(float,v[self.index[code]]))) for k,v in self.parts.items()}
                    result["prediction"] = dict(zip(LABELS, map(float,self.scores[self.index[code]])))
                self.reply(result)
            elif u.path == "/api/export":
                import io
                buf=io.StringIO(newline="")
                w=csv.writer(buf)
                w.writerow(["reviewer","track_id","labels","uncertain","note"])
                for code,r in saved.items():
                    w.writerow([reviewer,code,"|".join(r["labels"]),int(r["uncertain"]),r["note"]])
                self.send(200,("\ufeff"+buf.getvalue()).encode("utf-8"),"text/csv; charset=utf-8")
            else:
                self.reply({"error":"Không tìm thấy."},404)
        except (ValueError,KeyError) as e:
            self.reply({"error":str(e)},400)

    def do_POST(self):
        try:
            if self.path != "/api/review" or self.headers.get_content_type() != "application/json":
                raise ValueError("Yêu cầu không hợp lệ.")
            origin=self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                raise ValueError("Origin không hợp lệ.")
            n=int(self.headers.get("Content-Length",0))
            if not 0 < n <= 8192:
                raise ValueError("Dữ liệu không hợp lệ.")
            data=json.loads(self.rfile.read(n))
            who=reviewer_name(data["reviewer"])
            code=data["id"]
            if code not in self.tracks:
                raise ValueError("ID không hợp lệ.")
            labels=data["labels"]
            uncertain=data.get("uncertain",False)
            note=data.get("note","")
            if (not isinstance(labels,list) or len(labels)>3 or len(set(labels))!=len(labels)
                    or any(x not in LABELS for x in labels) or not isinstance(uncertain,bool)
                    or (not labels and not uncertain) or not isinstance(note,str) or len(note)>500):
                raise ValueError("Chọn tối đa 3 nhãn hoặc đánh dấu chưa chắc.")
            with closing(connect()) as db:
                db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?)",
                           (who,code,json.dumps(labels),int(uncertain),note,datetime.now(timezone.utc).isoformat()))
                db.commit()
            self.reply({"ok":True})
        except (ValueError,KeyError,TypeError) as e:
            self.reply({"error":str(e)},400)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8767)
    parser.add_argument("--open",action="store_true")
    args=parser.parse_args()
    Handler.tracks,Handler.scores,Handler.index=load()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        url=f"http://127.0.0.1:{args.port}"
        print("Mood Lab",url,flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

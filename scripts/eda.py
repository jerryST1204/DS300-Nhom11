"""Generate the dataset figures and train-only weak mood labels."""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from load_data import BASE, load_catalog, load_split

out = ROOT / "reports"
figs = out / "figures"
figs.mkdir(exist_ok=True)
tracks, vectors, masks = load_catalog()
m, labels, queries = load_split()
train = m["train"]
support = train.getnnz(0)
ids = {r["track_id"]: i for i, r in enumerate(tracks)}
rows = list(map(json.loads, (BASE / "processed/playlists.jsonl").read_text(encoding="utf8").splitlines()))
stats = json.loads((out / "stats.json").read_text())
blue, teal, orange = "#28578A", "#00796F", "#C45123"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#B8C6D0", "text.color": "#172E45"})


def panel(title, xlabel, height=4):
    fig, ax = plt.subplots(figsize=(7.6, height), layout="constrained")
    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=14)
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.18)
    return fig, ax


def save(fig, name):
    fig.savefig(figs / (name + ".png"), dpi=170)
    plt.close(fig)


def bars(name, title, xlabel, items, pct=False):
    fig, ax = panel(title, xlabel, max(3, len(items)*.3+1.3))
    names, values = zip(*items)
    rect = ax.barh(names, values, color=[teal]+[blue]*(len(items)-1), height=.65)
    ax.invert_yaxis()
    ax.bar_label(rect, labels=[f"{v:.1f}%" if pct else f"{v:,}".replace(",", ".") for v in values], padding=4)
    ax.set_xlim(0, max(values)*1.22)
    save(fig, name)


genres = Counter(g for r in tracks for g in r["genre"].split(" | ") if g)
artists = Counter(a for r in tracks for a in set(r["artist_normalized"].split(", "))
                  if a and a.casefold() not in {"nhiều nghệ sĩ", "various artists"})
years = Counter(int(r["release_year"]) for r in tracks if r["release_year"])
bars("genre", "12 nhãn phổ biến nhất", "Số bài • một bài có thể mang nhiều nhãn", genres.most_common(12))
bars("artists", "20 tên nghệ sĩ xuất hiện nhiều nhất", "Số bài có tên nghệ sĩ, kể cả hợp tác", artists.most_common(20))
fig, ax = panel("Năm công bố trên Zing", "Năm công bố • chỉ tính bài có năm")
ax.bar(*zip(*sorted(years.items())), color=blue)
ax.set_ylabel("Số bài")
ax.set_xticks(range(min(years), max(years)+1, 2))
save(fig, "year")
for name, values, edges, title, axis in [
    ("length", train.getnnz(1), [2, 5, 10, 20, 30, 50, 100], "Độ dài playlist train", "playlist"),
    ("frequency", support[support > 0], [1, 2, 3, 5, 10, 20, 50], "Số playlist train chứa mỗi bài", "bài")]:
    ticks = [str(a) if b == a+1 else f"{a}–{b-1}" for a,b in zip(edges, edges[1:])] + [f"≥{edges[-1]}"]
    counts = np.histogram(values, edges+[np.inf])[0]
    assert sum(counts)==len(values)
    bars(name, title, "Số " + axis, list(zip(ticks, counts)))
freq = np.sort(support[support > 0])[::-1]
fig, ax = panel("Đuôi dài của tương tác train", "Thứ hạng bài theo số playlist")
ax.loglog(np.arange(1,len(freq)+1), freq, color=blue, lw=2)
ax.set_ylabel("Số playlist chứa bài")
save(fig,"long_tail")
bars("coverage","Độ phủ đặc trưng trên 30.633 bài", "Tỷ lệ bài có vector", [(k.title(), 100*masks[k].mean()) for k in ("emotion","audio","summary","lyrics")], True)
bars("splits","Truy vấn test còn dùng được sau lọc", "Số truy vấn trong 158 playlist test", [(k.split("/")[-1].title(),r["test"]) for k,r in stats.items()])
with (ROOT/"source/audio.csv").open(encoding="utf8") as f:
    tempo = [float(r["tempo"]) for r in csv.DictReader(f)]
assert len(tempo)==masks["audio"].sum()
fig, ax = panel("Tempo đo trên các bản có âm thanh", "Nhịp/phút (BPM)")
ax.hist(tempo, bins=np.arange(70,186,5), color=teal, edgecolor="white")
ax.set_ylabel("Số bài")
save(fig,"tempo")
s = stats["full"]
bars("cold","Độ phủ của train trên đáp án test", "Số lượt đích", [("Đã gặp",s["targets"]-s["cold"]),("Chưa gặp",s["cold"])])

rules = {"thư giãn": "chill|thư giãn", "buồn": "buồn|thất tình", "vui": "vui vẻ|niềm vui|vui tươi",
         "năng động": "năng lượng|sôi động", "lãng mạn": "lãng mạn", "hoài niệm": "hoài niệm|hoài cổ"}
votes = defaultdict(lambda: defaultdict(set))
for r in rows:
    if r["split"] != "train":
        continue
    title = r["title"].casefold()
    if title.startswith(("những bài hát hay nhất của", "artist's story")):
        continue
    found = [k for k, pattern in rules.items() if re.search(r"\b("+pattern+r")\b", title)]
    if len(found)==1:
        for t in r["track_ids"]:
            votes[t][found[0]].add(r["playlist_id"])
result = []
for t, choices in sorted(votes.items()):
    if len(choices)!=1:
        continue
    mood, evidence = next(iter(choices.items()))
    assert evidence <= set(labels["train"]) and support[ids[t]] > 0
    result.append([t, mood, len(evidence), "|".join(sorted(evidence))])
with (out/"review/mood_pilot.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["track_id","weak_mood","playlist_count","train_playlist_ids"])
    w.writerows(result)
print(genres.most_common(3),artists.most_common(3),years.most_common(3))
print("length", np.median(train.getnnz(1)), "tempo",np.median(tempo),"top 10%",freq[:int(len(freq)*.1)].sum()/sum(freq))
print("mood",len(result),Counter(r[1] for r in result),"multiple",sum(r[2]>=2 for r in result),"ambiguous",len(votes)-len(result))

# Compare disjoint playlist sources and different artists to reduce trivial matches.
strong = [(ids[t], mood, set(e.split("|"))) for t,mood,n,e in result if n >= 2]
artist_sets = [set(r["artist_normalized"].casefold().split(", ")) for r in tracks]
x = vectors["emotion"][[i for i,_,_ in strong]]
sim = x @ x.T
for mood in sorted({m for _,m,_ in strong}):
    diffs = []
    for i,(a, label, src) in enumerate(strong):
        if label != mood:
            continue
        valid = [j for j,(b,_,other) in enumerate(strong)
                 if src.isdisjoint(other) and artist_sets[a].isdisjoint(artist_sets[b])]
        same = [j for j in valid if strong[j][1]==label]
        other = [j for j in valid if strong[j][1]!=label]
        if same and other:
            diffs.append(sim[i,same].mean()-sim[i,other].mean())
    print(mood, len(diffs), float(np.mean(diffs)) if diffs else None)

"""Zero-shot lyric-to-mood prototype similarity. No weak labels are used."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

LABELS = {
    "sad": ("Buồn", ["Nỗi buồn mất mát và chia ly", "Giai điệu u sầu, đau lòng, cô đơn"]),
    "happy": ("Vui", ["Niềm vui hạnh phúc, tươi cười", "Âm nhạc vui vẻ, rộn ràng và lạc quan"]),
    "calm": ("Thư giãn", ["Bình yên, thư thái, dịu nhẹ", "Cảm giác êm đềm và thư giãn"]),
    "energetic": ("Năng động", ["Sôi nổi mạnh mẽ, nhiều năng lượng", "Nhịp điệu thúc đẩy vận động và hào hứng"]),
    "nostalgic": ("Hoài niệm", ["Nhớ về ngày xưa và những kỷ niệm", "Hoài niệm, nhớ quê hương hay quá khứ"]),
    "romantic": ("Lãng mạn", ["Tình yêu trìu mến, lãng mạn", "Cảm giác yêu thương ngọt ngào và gần gũi"]),
    "tense": ("Căng thẳng", ["Căng thẳng, bất an, hồi hộp", "Cảm giác dồn dập, lo lắng và kịch tính"]),
    "solemn": ("Trang nghiêm", ["Nghiêm trang, trang trọng và uy nghi", "Cảm giác trang nghiêm, thành kính và tôn nghiêm"]),
}
DIGEST = "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab"
API = "http://127.0.0.1:11434/api/"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", type=Path, default=Path(".work/audio_lyrics_subset"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with urlopen(API+"tags", timeout=10) as r:
        models = json.load(r)["models"]
    if not any(m["name"] == "bge-m3:latest" and m["digest"] == DIGEST for m in models):
        raise ValueError("BGE-M3 digest differs from the lyric embedding model")
    ids = json.loads((args.subset/"track_ids.json").read_text(encoding="utf8"))
    lyrics = np.load(args.subset/"lyrics.npy", mmap_mode="r")
    if lyrics.shape != (len(ids),1024) or len(set(ids)) != len(ids):
        raise ValueError("Invalid aligned lyrics")
    prompts = ["Bài hát thể hiện cảm xúc: "+s+"." for _, texts in LABELS.values() for s in texts]
    req = Request(API+"embed", json.dumps(dict(model="bge-m3:latest",input=prompts,
                  options=dict(num_gpu=0))).encode(), {"Content-Type":"application/json"})
    with urlopen(req, timeout=180) as r:
        x = np.asarray(json.load(r)["embeddings"], dtype=np.float32)
    if x.shape != (len(prompts),1024) or not np.isfinite(x).all():
        raise ValueError("Invalid prototype embeddings")
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    prototypes = x.reshape(len(LABELS),2,1024).mean(axis=1)
    prototypes /= np.linalg.norm(prototypes,axis=1,keepdims=True)
    scores = np.asarray(lyrics) @ prototypes.T
    if not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    args.output.mkdir(parents=True)
    np.save(args.output/"scores.npy", scores)
    np.save(args.output/"prototypes.npy", prototypes)
    (args.output/"track_ids.json").write_text(json.dumps(ids), encoding="utf8")
    meta = dict(method="Zero-shot BGE-M3 lyric/prototype cosine", model_digest=DIGEST,
                labels={k:v[0] for k,v in LABELS.items()}, prompts=prompts,
                count=len(ids), score_meaning="Cosine similarity, uncalibrated; not probability",
                audio_used=False, weak_labels_used=False, human_validated=False)
    (args.output/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
    print("Saved",scores.shape,"to",args.output)


if __name__ == "__main__":
    main()

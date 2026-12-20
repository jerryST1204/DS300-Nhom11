from load_data import load_catalog, load_split, song_index

matrices, playlist_ids, queries = load_split()

train = matrices["train"]

print("Train shape:", train.shape)
print("Train interactions:", train.nnz)
print("First train playlist:", playlist_ids["train"][0])
print("Density:", f"{train.nnz / (train.shape[0] * train.shape[1]):.4%}")

# axis=0 đếm theo cột. Mỗi cột ứng với một bài hát.
counts = train.getnnz(axis=0)
print("Tracks seen in train:", (counts > 0).sum())
print("Tracks seen once:", (counts == 1).sum())
print("Tracks unseen in train:", (counts == 0).sum())

validation = [q for q in queries if q["split"] == "val"]
print("Validation queries:", len(validation))
first = validation[0]
print("First validation playlist:", first["playlist_id"])
print("Seeds:", first["seed_ids"])
print("Excluded:", first["excluded_ids"])
print("Number of targets:", len(first["target_ids"]))

# Chỉ thống kê đáp án để hiểu dữ liệu, không đưa chúng vào mô hình.
tracks, _, _ = load_catalog()
lookup = song_index(tracks)
targets = [t for q in validation for t in q["target_ids"]]
cold = sum(counts[lookup[t]] == 0 for t in targets)
print("Validation target occurrences:", len(targets))
print("Unseen target occurrences:", cold, f"({cold / len(targets):.2%})")

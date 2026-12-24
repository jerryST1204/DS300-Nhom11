"""Export the Audio + Lyrics intersection without changing the serving catalog."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from load_data import AUDIO_COLUMNS, BASE, load_catalog, load_split
from scripts.evaluate_audio_lyrics_joint import merged_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tracks, vectors, masks = load_catalog()
    train = load_split()[0]['train']
    audio, audio_mask, audio_info = merged_audio(tracks, args.inputs, train)
    indices = np.flatnonzero(audio_mask & masks['lyrics'])
    ids = [tracks[i]['track_id'] for i in indices]
    args.output.mkdir(parents=True)
    fields = ['track_id','title','artist','genre','release_year','language','page_url']
    with (args.output/'tracks.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for i in indices:
            row = dict(tracks[i])
            writer.writerow(row)
    np.save(args.output/'audio.npy', audio[indices])
    np.save(args.output/'lyrics.npy', np.asarray(vectors['lyrics'][indices], dtype=np.float32))
    (args.output/'track_ids.json').write_text(json.dumps(ids, ensure_ascii=False), encoding='utf8')
    manifest = dict(count=len(ids), audio_dimensions=len(AUDIO_COLUMNS), audio_columns=AUDIO_COLUMNS,
                    lyrics_dimensions=int(vectors['lyrics'].shape[1]),
                    row_alignment='audio.npy and lyrics.npy follow track_ids.json',
                    audio_preprocessing='Standardize on original Train audio rows, then L2 normalize',
                    lyrics_preprocessing='Existing BGE-M3 normalized embeddings',
                    audio_sources=audio_info,
                    source_manifest_sha256=hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

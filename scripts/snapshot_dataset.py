"""Snapshot current working inputs and results without replacing previous snapshots."""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import hashlib,json,shutil,sqlite3,subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.work/dataset_snapshots'/datetime.now().strftime('baseline_%Y%m%d_%H%M%S')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    files=set()
    for folder in ['data','reports/zing_only','reports/lyrics_comparison','reports/review','recommendation/results/test']:
        files.update(p for p in (ROOT/folder).rglob('*') if p.is_file())
    for folder in ['scripts','recommendation','assistant']:
        files.update((ROOT/folder).rglob('*.py'))
    files.update(ROOT/p for p in ['load_data.py','assistant/tests/lyrics50.json','assistant/tests/cases.csv','reports/paper/main.tex','reports/paper/main.pdf'])
    hashes={}
    for src in sorted(files):
        rel=src.relative_to(ROOT)
        dst=OUT/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        hashes[rel.as_posix()]=digest(src)
    checkpoint='.work/lyrics_overnight/progress.sqlite'
    dest=OUT/checkpoint
    dest.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect((ROOT/checkpoint).as_uri()+'?mode=ro',uri=True)) as source, closing(sqlite3.connect(dest)) as copy:
        source.backup(copy)
        assert copy.execute('pragma integrity_check').fetchone()==('ok',)
        assert source.execute('select * from results order by id').fetchall()==copy.execute('select * from results order by id').fetchall()
    hashes[checkpoint]=digest(dest)
    for name,value in hashes.items():
        assert digest(OUT/name)==value,name
    metadata=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  working_tree=True,bytes=sum((OUT/k).stat().st_size for k in hashes),sha256=hashes)
    (OUT/'snapshot.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(OUT,len(hashes),metadata['bytes'])
if __name__=='__main__':
    main()

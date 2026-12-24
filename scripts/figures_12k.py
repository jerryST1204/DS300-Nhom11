import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=Path('reports/paper/figures')
    d=json.loads(Path('reports/experiment_12k/ranking.json').read_text())['splits']['test']['metrics']
    fig,ax=plt.subplots(figsize=(3.5,2.7))
    ax.barh(list(d),[v['ndcg10'] for v in d.values()],color='#208476')
    ax.invert_yaxis()
    ax.set_xlabel('NDCG@10')
    ax.set_xlim(0,.5)
    fig.tight_layout()
    fig.savefig(out/'retrieval.pdf')
    plt.close(fig)
    rows=json.loads(Path('reports/experiment_12k/ablation.json').read_text())['rows']
    vals=[r for r in rows if r['seeds']==3]
    fig,ax=plt.subplots(figsize=(3.5,2.2))
    ax.bar(['None','Lyrics','Audio','Both'],[r['ndcg10'] for r in vals],color='#365e91')
    ax.set_ylabel('NDCG@10 Validation')
    ax.set_ylim(0,.4)
    fig.tight_layout()
    fig.savefig(out/'ablation.pdf')
    plt.close(fig)
if __name__=='__main__': main()

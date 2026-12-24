"""Replay original inputs against current direct recommendation and fallback contracts."""
import json
from pathlib import Path
from assistant.engine import MusicEngine
from assistant.seeds import matches

def main():
    root=Path(__file__).resolve().parents[1]
    import subprocess,sys,uuid
    # Evaluate in a separate process to release model memory before replay checks.
    name='dialogue_check_'+uuid.uuid4().hex
    path=root/'assistant/results'/(name+'.json')
    subprocess.run([sys.executable,'-X','utf8','-m','assistant.evaluate',name],cwd=root,check=True,stdout=subprocess.DEVNULL)
    run=json.loads(path.read_text(encoding='utf8'))
    path.unlink()
    m=MusicEngine()
    def data(code):
        return m.finder.rows[m.finder.lookup[code]]
    checks={}
    for c in run['cases']:
        t=c['turns'][-1]
        ids=t['items']
        ok=c['passed']
        if c['id'] in ['11','12','13','14','15']:
            rows=[data(x) for x in ids]
            ok=(t['status']=='ready' and not t['seed_ids'] and len(set(ids))==10 and
                all({'11':'vi' in r['language'] and 'vpop' in r['genres'],
                     '12':'tru_tinh' in r['genres'],'13':'en' in r['language'],
                     '14':'le quyen' in r['artists'],'15':r['mood']=='sad'}[c['id']] for r in rows))
        if c['goal'].startswith('fallback_'):
            default=m.reply(m.session(),t['text'])
            ok=(t['fallback']==c['goal'][9:] and t['mode']==default['mode'] and
                bool(ids) and ids==[r['track_id'] for r in default['items']])
        checks[c['id']]=ok
    extra={}
    def ask(text,session=None):
        r=m.reply(session or m.session(),text)
        ids=[x['track_id'] for x in r['items']]
        assert len(ids)==len(set(ids)) and not set(ids).intersection(r['excluded_ids'])
        assert all(matches(data(x),r['hard_constraints']) for x in ids)
        extra[text]=dict(status=r['status'],hard=r['hard_constraints'],soft=r['soft_preferences'],
                         message=r['message'],items=ids,lyrics=r.get('lyrics_request'))
        return extra[text]
    a=ask('Nhạc của Vũ.')
    assert a['hard']['artists']==['Vũ.'] and len(a['items'])==10
    a=ask('Nhạc Indie Việt')
    assert a['hard']==dict(genres=['indie'],language=['vi']) and 'Indie' in a['message'] and not a['items']
    a=ask('Nhạc Việt trước 1901')
    assert a['status']=='shortfall' and '1900' in a['message']
    a=ask('Ưu tiên nhạc nhẹ nhàng')
    assert a['items'] and all(data(x)['mood']=='relaxing' for x in a['items'])
    session=m.session()
    a=ask('Nhạc Việt từ 2020 đến 2024',session)
    assert a['hard']==dict(language=['vi'],year_min=2020,year_max=2024) and a['items']
    b=ask('Đừng cho tôi nhạc rap',session)
    assert b['hard']['exclude_genres']==['rap'] and b['items']
    c=ask('Cho thêm 5 bài giống vậy',session)
    assert len(c['items'])==5 and c['hard']==b['hard'] and set(c['items']).isdisjoint(a['items']+b['items'])
    d=ask('Thôi chuyển sang nhạc Anh',session)
    assert d['hard']==dict(b['hard'],language=['en']) and d['items']
    for text,kind in [('Nhạc nói về tình yêu đơn phương','topic'),('Tôi nhớ một câu hát trong bài','quote'),('Tìm bài có câu anh nhớ em','quote')]:
        a=ask(text,session)
        assert a['lyrics']['kind']==kind and a['hard']==d['hard']
        if a['items']:
            assert a['status'] in ('ready','shortfall')
        else:
            assert a['status']=='clarify' and a['message']
    assert ask('Nhạc không lời')['items']
    a=ask('Nhạc của Đen Vâu')
    assert a['items'] and all('den' in data(x)['artists'] for x in a['items'])
    a=ask('Bài hát Đừng Làm Trái Tim Anh Đau của Sơn Tùng M-TP')
    assert a['status']=='clarify' and 'nghệ sĩ' in a['message']
    result=dict(original_summary=run['summary'],legacy=run['summary']['passed'],current=sum(checks.values()),checks=checks,extra=extra)
    (root/'reports/zing_only/dialogue_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(result['legacy'],result['current'],[k for k,v in checks.items() if not v],len(extra))
if __name__=='__main__':
    main()

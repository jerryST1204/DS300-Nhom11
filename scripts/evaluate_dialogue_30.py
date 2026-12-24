"""Functional checks for 30 prewritten Vietnamese dialogue scenarios."""
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from assistant.engine import MusicEngine
from assistant.seeds import matches

# Each turn specifies hard constraints expected to persist, plus optional quantity/status.
def turn(text, hard=None, quantity=None, status=None):
    return dict(text=text, hard=hard or {}, quantity=quantity, status=status)

CASES = [
 [turn('Gợi ý 5 bài nhạc Việt', {'language':['vi']},5)],
 [turn('Cho 3 bài nhạc tiếng Anh', {'language':['en']},3)],
 [turn('Gợi ý 4 bài rap', {'genres':['rap']},4)],
 [turn('Cho 3 bài bolero', {'genres':['bolero']},3)],
 [turn('Gợi ý 3 bài jazz', {'genres':['jazz']},3)],
 [turn('Cho 3 bài rock', {'genres':['rock']},3)],
 [turn('Gợi ý 3 bài nhạc không lời', {'genres':['instrumental']},3)],
 [turn('Cho 3 bài nhạc Việt sau 2020', {'language':['vi'],'year_min':2021},3)],
 [turn('Cho 3 bài nhạc Anh trước 2010', {'language':['en'],'year_max':2009},3)],
 [turn('Cho 3 bài từ năm 2015 đến 2020', {'year_min':2015,'year_max':2020},3)],
 [turn('Gợi ý 5 bài nhạc Việt tránh rap', {'language':['vi'],'exclude_genres':['rap']},5)],
 [turn('Cho 4 bài jazz không live', {'genres':['jazz'],'exclude_versions':['live']},4)],
 [turn('Cho 3 bài nhạc Việt không remix', {'language':['vi'],'exclude_versions':['remix']},3)],
 [turn('Gợi ý 3 bài nhạc Anh tránh cover', {'language':['en'],'exclude_versions':['cover']},3)],
 [turn('Gợi ý 3 bài của Mỹ Tâm', {'artists':['Mỹ Tâm']},3)],
 [turn('Cho 4 bài của Lệ Quyên', {'artists':['Lệ Quyên']},4)],
 [turn('Gợi ý 3 bài nhạc Việt', {'language':['vi']},3),turn('Cho thêm 3 bài giống vậy', {'language':['vi']},3)],
 [turn('Cho 3 bài nhạc Việt sau 2020', {'language':['vi'],'year_min':2021},3),turn('Tránh rap', {'language':['vi'],'year_min':2021,'exclude_genres':['rap']},3)],
 [turn('Cho 3 bài nhạc Việt', {'language':['vi']},3),turn('Đổi sang nhạc Anh', {'language':['en']},3)],
 [turn('Gợi ý 3 bài pop', {'genres':['pop']},3),turn('Thêm jazz', {'genres':['pop','jazz']},3)],
 [turn('Cho 3 bài nhạc Việt sau 2020', {'year_min':2021},3),turn('Đổi sang trước 2010', {'year_max':2009},3)],
 [turn('Gợi ý 3 bài nhạc Việt tránh rap', {'exclude_genres':['rap']},3),turn('Bỏ giới hạn ngôn ngữ', {'exclude_genres':['rap']},3)],
 [turn('Cho 3 bài nhạc Việt', {'language':['vi']},3),turn('Chỉ lấy 2 bài', {'language':['vi']},2)],
 [turn('Cho 3 bài jazz', {'genres':['jazz']},3),turn('Cho thêm 3 bài khác', {'genres':['jazz']},3),turn('Cho thêm 3 bài khác', {'genres':['jazz']},3)],
 [turn('Cho 3 bài nhạc Việt', {'language':['vi']},3),turn('Chỉ tiếng Việt và không lấy tiếng Việt',status='clarify')],
 [turn('Chỉ rap nhưng không rap',status='clarify')],
 [turn('Sau 2022 và trước 2010',status='clarify')],
 [turn('Gợi ý 0 bài nhạc Việt',status='clarify')],
 [turn('Cho 101 bài jazz',status='clarify')],
 [turn('Nhạc Việt trước 1901', {'language':['vi'],'year_max':1900},status='shortfall')],
]

def main():
    out=Path('reports/expanded_12k/dialogue_30_verified.json')
    if out.exists(): raise FileExistsError(out)
    engine=MusicEngine(adaptive=True); results=[]
    for i,case in enumerate(CASES,1):
        session=engine.session(); turns=[]; seen=set()
        for spec in case:
            r=engine.reply(session,spec['text']); ids=[t['track_id'] for t in r['items']]; hard=r['hard_constraints']
            expected=spec['status']
            excluded=set(r['excluded_ids'])
            available=sum(t['track_id'] not in excluded and matches(t,hard) for t in engine.finder.rows)
            quantity_ok=(spec['quantity'] is None or (r['quantity']==spec['quantity'] and
                (len(ids)==spec['quantity'] or (r['status']=='shortfall' and len(ids)==min(available,spec['quantity'])))))
            checks={
                'status': r['status']==expected if expected else r['status'] in ('ready','shortfall'),
                'hard': all(set(hard.get(k,[]))==set(v) if isinstance(v,list) else hard.get(k)==v for k,v in spec['hard'].items()),
                'quantity_or_verified_shortfall': quantity_ok,
                'unique':len(ids)==len(set(ids)) and not set(ids)&seen,
                'constraints':all(matches(engine.finder.rows[engine.finder.lookup[t]],hard) for t in ids),
                'excluded':not set(ids)&set(r['excluded_ids'])}
            turns.append(dict(text=spec['text'],status=r['status'],count=len(ids),available=available,checks=checks,passed=all(checks.values())))
            seen.update(ids)
        results.append(dict(case=i,passed=all(t['passed'] for t in turns),turns=turns))
        print(i,results[-1]['passed'],flush=True)
    report=dict(scenarios=len(results),turns=sum(len(x['turns']) for x in results),passed=sum(x['passed'] for x in results),results=results)
    with out.open('x',encoding='utf8') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print('Summary',report['passed'],'/',report['scenarios'],flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()

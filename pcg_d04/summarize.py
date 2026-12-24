"""Predefined subject-level D04 comparisons, retaining the individual denominators."""
from common import *

KEYS=[k+str(lo) for lo in (100,25) for k in ('projection','cosine','error')]
WEAK='grade1_full'


def stack(kind):
    a=[r for i in range(4) for r in read(f'{kind}_{i}.csv')]
    a.sort(key=lambda r:(r['record'],r['noise'],r['method']))
    write(kind+'_cases.csv',a)
    g=defaultdict(list)
    for r in a:
        g[r['noise'],r['method']].append(r)
    return g


def summarize(g,added=False):
    keys=['projection','cosine','error'] if added else KEYS
    summary,individual=[],[]
    groups=['injected'] if added else [WEAK,'grade1_partial','grade23','absent','normal_absent','all_labelled']
    for group in groups:
        for noise in NOISES:
            for method in METHODS:
                rows=g[noise,method]
                if not added:
                    rows=[r for r in rows if int(r['eligible']) and
                        (r['group']==group or (group=='normal_absent' and r['group']=='absent' and r['outcome']=='Normal')
                         or (group=='all_labelled' and int(r['target'])))]
                subjects=average(rows,keys)
                meta=dict(group=group,noise=noise,method=method)
                for person,x in subjects.items():
                    individual.append(dict(**meta,subject=person,**dict(zip(keys,x))))
                a=np.stack(list(subjects.values()))
                result=dict(**meta,subjects=len(a),visits=len({r['visit'] for r in rows}),
                    sites=len({(r['visit'],r['site']) for r in rows}),recordings=len(rows))
                for j,k in enumerate(keys):
                    result[k]=a[:,j].mean()
                    result[k+'_min']=a[:,j].min()
                    result[k+'_max']=a[:,j].max()
                summary.append(result)
    tag='injection' if added else 'fidelity'
    write(tag+'_summary.csv',summary)
    write(tag+'_people.csv',individual)
    if not added:
        write('grade1_people.csv',[r for r in individual if r['group']==WEAK])


def calls(rows,group,normal):
    sites=defaultdict(list)
    for r in rows:
        if r['complete']!='1' or r['eligible']!='1':
            continue
        positive=r['target']=='1'
        if positive and group!='all' and r['group']!=group:
            continue
        if not positive and normal and r['outcome']!='Normal':
            continue
        sites[positive,r['subject'],r['visit'],r['site']].append(float(r['score_pos']))
    people={True:{},False:{}}
    for (positive,person,visit,site),scores in sites.items():
        people[positive][person]=max(people[positive].get(person,0),float(np.mean(scores)))
    assert not set(people[True]).intersection(people[False])
    return people


def detect(g):
    table,personal=[],[]
    for group in (WEAK,'all'):
        for normal in (False,True):
            base=calls(g['none','raw'],group,normal)
            active={p for p,s in base[True].items() if s>=.5}
            for noise in NOISES:
                for method in METHODS:
                    scores=calls(g[noise,method],group,normal)
                    meta=dict(group=group,control='normal_absent' if normal else 'absent',noise=noise,method=method)
                    for target in [True,False]:
                        assert set(scores[target])==set(base[target])
                        for p,v in scores[target].items():
                            personal.append(dict(**meta,subject=p,positive=int(target),
                                original_score=base[target][p],score=v,called=int(v>=.5)))
                    correct={p for p,s in scores[True].items() if s>=.5}
                    P,N=len(scores[True]),len(scores[False])
                    tp=len(correct)
                    fp=sum(v>=.5 for v in scores[False].values())
                    tpr=100*tp/P
                    tnr=100*(N-fp)/N
                    table.append(dict(**meta,positive=P,negative=N,tp=tp,fn=P-tp,tn=N-fp,fp=fp,
                        sensitivity=tpr,specificity=tnr,accuracy=100*(tp+N-fp)/(P+N),
                        balanced_accuracy=(tpr+tnr)/2,original_detected=len(active),
                        retained=len(active&correct),lost=len(active-correct),new=len(correct-active)))
    write('classification.csv',table)
    write('predictions.csv',personal)


if __name__=='__main__':
    real=stack('real')
    added=stack('added')
    summarize(real)
    summarize(added,True)
    detect(real)
    for file in ['fidelity_summary.csv','injection_summary.csv','classification.csv']:
        for r in read(file):
            if r['group'] not in (WEAK,'injected') or r.get('control','absent')!='absent':
                continue
            if r['method']=='d02' or r['noise'] in ('none','pink') and r['method']=='raw':
                print(r['group'],r['noise'],r['method'],*(round(float(r[k]),3) for k in
                      ('subjects','projection100','cosine100','error100','projection','cosine','error',
                       'tp','positive','tn','negative','accuracy','balanced_accuracy','retained') if k in r))
